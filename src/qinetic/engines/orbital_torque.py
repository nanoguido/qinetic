"""
Orbital torque: an orbital angular momentum accumulation in a ferromagnet becomes a spin accumulation through the
atomic spin-orbit coupling lambda L.S of the ferromagnet, and that spin accumulation exerts a torque on the
magnetization through the exchange coupling (D. Go and H.-W. Lee, PRR 2, 013177 (2020); D. Lee, D. Go et al.,
Nat. Commun. 12, 6710 (2021)).  This module builds the microscopic models and the bilayer phenomenology; the
linear response itself is engines.torques.response (Boltzmann + intrinsic parts).

MICROSCOPIC MODEL (l shell x spin, basis index 2 orbital + spin; l = 1: p_x, p_y, p_z, 6 bands; l = 2: d_xy, d_yz,
d_zx, d_x2-y2, d_z2, 10 bands, with an optional crystal field, e.g. cubic t2g/eg splitting 10Dq)
-------------------------------------------------------------------------------------------------------------
    H(k) = eps(k) + alpha_OR (L_x k_y - L_y k_x) + Delta sigma.m + lambda L.sigma           (continuum, eps = k^2/2m)
    H(k) = -2t (cos kx + cos ky) + alpha_OR (L_x sin ky - L_y sin kx) + Delta sigma.m + lambda L.sigma   (square lattice)
alpha_OR: orbital Rashba texture of the interface (Park, Kim and Han, PRL 107, 156803 (2011); Go et al., Sci. Rep. 7,
46742 (2017)); an electric field E = x drives the orbital Edelstein accumulation delta<L_y> even at lambda = 0.
lambda L.sigma = 2 lambda L.S is the atomic spin-orbit coupling of the ferromagnet in the convention of
engines.torques.go2018_sp_cubic (alpha_so L.sigma).  Delta sigma.m: exchange on the spin only.
The orbital texture is the same for every l (alpha L x k with the L matrices of the shell, orbital_operators); the
d version is a minimal model of a 3d ferromagnet, not a Slater-Koster fit of Ni or Fe.
Torque on the magnetization (engines.torques.spin_orbit_torque, n_orb = 2l + 1):  T = -Delta m x delta<sigma>,
T = tau_FL m x (z x E) + tau_DL m x ((z x E) x m).

ORBITAL-TO-SPIN CONVERSION
--------------------------
eta_LS = delta<S_perp> / delta<L_perp>  (both in units of hbar, components perpendicular to m): the spin angular
momentum carried with the injected orbital angular momentum.  Closed forms:
  * lambda = 0: the Hamiltonian is H_orb x 1 + 1 x Delta sigma.m and the field couples only to the orbital factor,
    so delta<sigma> = 0 exactly: no torque (the orbital accumulation alone does not act on m).
  * small lambda (first order, Boltzmann part): with spin quantized along m, the band (l, s = +-1) acquires
    <sigma_perp> = s (lambda / Delta) <L_perp>_l, so
        delta<sigma_perp>^(1) = (lambda / Delta) [delta<L_perp>_orb(mu - Delta) - delta<L_perp>_orb(mu + Delta)]
    (first_order_spin_density), delta<L>_orb(mu) the orbital Edelstein accumulation of the spinless orbital model
    (orbital_rashba_lattice, engines.torques.orbital_rashba) at the chemical potential of each spin sector.  The
    first-order field-like torque, -Delta m x delta<sigma>^(1), is lambda times the SPIN POLARIZATION of the orbital
    accumulation (Delta cancels for small Delta: ~ 2 lambda Delta d delta<L>/d mu): odd in lambda, its sign that of
    lambda (Go and Lee 2020).  In the continuum orbital Rashba model the orbital Edelstein effect does not depend on
    the filling (-e m alpha / 2 pi per spin), the two spin sectors cancel and the torque starts at lambda^2 (tests).
  * small lambda, intrinsic (damping-like) part: first-order perturbation theory of the interband formula of
    engines.torques in V = lambda L.sigma.  Only the spin-flip part of L.sigma enters; two groups of terms
    (first_order_intrinsic): (i) orbital interband pairs (l s, l' s) with one spin-flipped first-order state,
    (ii) the spin-precession pair (l s, l -s), energy distance 2 Delta, with the first-order velocity.  Everything
    is evaluated on the spinless orbital model; checked against the full 2(2l+1)-band numerics.
  * lambda >> alpha k_F, Delta, Fermi level inside one j multiplet: projection (Wigner-Eckart) P S P = c_S J,
    P L P = c_L J with c_S = [j(j+1) + s(s+1) - l(l+1)] / 2j(j+1), c_L = [j(j+1) + l(l+1) - s(s+1)] / 2j(j+1), so
        eta_LS -> c_S / c_L          (lande_conversion; p shell: j = 1/2: -1/4, j = 3/2: +1/2;
                                                        d shell: j = 3/2: -1/6, j = 5/2: +1/4)
    with the sign of <L.S> = [j(j+1) - l(l+1) - s(s+1)]/2 in that multiplet.  For lambda > 0 the j = l - 1/2 multiplet
    lies lowest (less than half filled shell, <L.S> < 0) and j = l + 1/2 on top (more than half filled, <L.S> > 0, as
    for Ni and Co: Hund's third rule).  The sign of the orbital torque follows <L.S> at the Fermi level, which is
    the statement of Lee et al. (2021): C_FM has the sign of R_FM = <L.S> and grows with it (largest in Ni).
  * j = 1/2 doublet (lambda > 0, Fermi level below the j = 3/2 bands): with J = tau/2, P sigma P = -tau/3,
    P L P = 2 tau/3, so the doublet is the spin Rashba ferromagnet of engines.torques with
        alpha' = 2 alpha_OR / 3,   Delta' = -Delta / 3,   E_F' = E_F + 2 lambda,
    and the torque -Delta m x delta<sigma> = -Delta' m x delta<tau> is exactly the spin-orbit torque of that model:
    the spin-only limit reproduces the existing SOT engine and its closed forms (Manchon and Zhang 2008 field-like,
    Kurebayashi et al. 2014 damping-like), to O(1/lambda) (doublet_limit).  The damping-like (intrinsic) part
    converges fast; the field-like (Boltzmann) part and eta_LS carry a clean 1/lambda correction (admixture of the
    j = 3/2 states by the exchange), removed by the extrapolation 2 X(2 lambda) - X(lambda) (tutorial 51).

BILAYER (light metal / ferromagnet, Lee et al. 2021)
----------------------------------------------------
A light (or heavy) metal of thickness t_N with spin and orbital Hall conductivities sigma_SH, sigma_OH (same units)
injects a spin and an orbital current into the ferromagnet.  The net damping-like torque conductivity is
    sigma_net = sigma_SH f_s + C_FM sigma_OH f_L,          f_X = 1 - sech(t_N / lambda_X)
(Lee et al. 2021: sigma_net = sigma_SH + C_FM sigma_OH for thick metals; f_X: transparent interface, open far face,
the standard spin Hall torque thickness factor, Liu et al., PRL 106, 036601 (2011)), with C_FM the orbital-to-spin
conversion of the ferromagnet.  The ferromagnet converts over a depth lambda_LF (long-range orbital torque: Go et
al., PRB 103, L121113 (2021); Hayashi et al., Commun. Phys. 6, 32 (2023)):  C_FM(t_F) = C_FM tanh(t_F / lambda_LF),
the Onsager partner of the orbital pumping ratio eta_L(t_F) of experiments.orbital_pumping.  When sigma_SH and
sigma_OH have opposite signs (Ta: sigma_SH < 0, sigma_OH > 0) the torque sign changes at
    C_FM* = -sigma_SH f_s / (sigma_OH f_L)                   (conversion_threshold),
so a strong converter (Ni) gives the sign of sigma_OH and a weak one (CoFeB) the sign of sigma_SH: the Ni/Ta
sign anomaly of Lee et al. (2021).  orbital_hall_profile solves the orbital accumulation across the metal with
engines.accumulation.solve_stack and gives the same factor f_L (tests).
Units: code units (hbar = e = 1) for the microscopic part; the bilayer part only uses ratios.
"""
import math

import numpy as np

from . import torques as TQ
from .torques import fermi

__all__ = ["orbital_operators", "cubic_crystal_field", "spin_orbital_operators", "p_spin_operators",
           "orbital_ferromagnet", "orbital_ferromagnet_lattice", "orbital_rashba_lattice", "orbital_rashba_continuum",
           "orbital_torque", "first_order_spin_density", "first_order_intrinsic",
           "fermi_surface_LS", "lande_conversion", "doublet_limit", "net_torque_conductivity",
           "conversion_threshold", "thickness_factor", "conversion_depth", "orbital_hall_profile"]


# ====================================================================================== operators and models
def orbital_operators(l=1):
    """(L_x, L_y, L_z) (units of hbar) on the real orbitals of an l shell.
    l = 1: (p_x, p_y, p_z), (L_k)_ij = -i eps_kij (engines.torques.p_matrices).
    l = 2: (d_xy, d_yz, d_zx, d_x2-y2, d_z2), from the |l m> matrices (Condon-Shortley) by
        d_z2 = |0>, d_zx = (|-1> - |1>)/sqrt2, d_yz = i(|-1> + |1>)/sqrt2, d_x2-y2 = (|2> + |-2>)/sqrt2,
        d_xy = -i(|2> - |-2>)/sqrt2;  the matrices are purely imaginary (real orbitals carry <L> = 0)."""
    if l == 1:
        return list(TQ.p_matrices())
    if l != 2:
        raise ValueError("orbital_operators: l = 1 (p) or 2 (d)")
    ms = np.arange(l, -l - 1, -1)                                     # m = 2, 1, 0, -1, -2
    Lz = np.diag(ms).astype(complex)
    Lp = np.zeros((5, 5), complex)
    for i, mm in enumerate(ms[1:], start=1):                          # L+ |m> = sqrt(l(l+1) - m(m+1)) |m+1>
        Lp[i - 1, i] = np.sqrt(l * (l + 1) - mm * (mm + 1))
    Lx, Ly = (Lp + Lp.conj().T) / 2, (Lp - Lp.conj().T) / 2j
    idx = {mm: i for i, mm in enumerate(ms)}
    U = np.zeros((5, 5), complex)                                      # columns: real orbitals in the |m> basis
    r2 = 1 / np.sqrt(2)
    U[idx[2], 0], U[idx[-2], 0] = -1j * r2, 1j * r2                    # xy
    U[idx[-1], 1], U[idx[1], 1] = 1j * r2, 1j * r2                     # yz
    U[idx[-1], 2], U[idx[1], 2] = r2, -r2                              # zx
    U[idx[2], 3], U[idx[-2], 3] = r2, r2                               # x2-y2
    U[idx[0], 4] = 1.0                                                 # z2
    return [U.conj().T @ M @ U for M in (Lx, Ly, Lz)]


def cubic_crystal_field(dq10):
    """Diagonal crystal field of the d basis (xy, yz, zx, x2-y2, z2) in a cubic (octahedral) environment:
    t2g at -0.4 x 10Dq, eg at +0.6 x 10Dq (barycentre kept)."""
    return np.array([-0.4, -0.4, -0.4, 0.6, 0.6]) * dq10


def spin_orbital_operators(l=1):
    """(L, sigma, L.sigma) on the basis orbital x spin (index 2 orbital + spin) of an l shell."""
    L0 = orbital_operators(l)
    n = 2 * l + 1
    L = [np.kron(M, np.eye(2)) for M in L0]
    sig = [2 * S for S in TQ.spin_operators(n)]
    return L, sig, sum(L[k] @ sig[k] for k in range(3))


def p_spin_operators():
    """(L, sigma, L.sigma) on the 6-dim basis p (x, y, z) x spin (index 2 orbital + spin): L = list of 3 (units of
    hbar), sigma = list of 3 Pauli matrices (spin = sigma/2), Lsigma = sum_k L_k sigma_k."""
    return spin_orbital_operators(1)


def _shell(d):
    """l of a model of dimension d = 2 (2l + 1) (spinful) or 2l + 1 (spinless)."""
    for l in (1, 2):
        if d in (2 * (2 * l + 1), 2 * l + 1):
            return l
    raise ValueError(f"orbital_torque: no p or d shell of dimension {d}")


def _crystal(l, crystal_field):
    n = 2 * l + 1
    if crystal_field is None:
        return np.zeros(n)
    cf = np.atleast_1d(np.asarray(crystal_field, float))
    if cf.size == 1:
        if l != 2:
            raise ValueError("a scalar crystal field (10Dq) needs l = 2")
        return cubic_crystal_field(float(cf[0]))
    return cf


def _local_terms(Delta, lam, m, l=1, crystal_field=None):
    L, sig, Ls = spin_orbital_operators(l)
    m = np.asarray(m, float) / np.linalg.norm(m)
    cf = np.kron(np.diag(_crystal(l, crystal_field)), np.eye(2))
    return L, Delta * sum(m[k] * sig[k] for k in range(3)) + lam * Ls + cf


def orbital_ferromagnet(alpha, Delta, lam, m=(0.0, 0.0, 1.0), mass=0.5, l=1, crystal_field=None):
    """Continuum orbital ferromagnet of an l shell (l = 1: p, 6 bands; l = 2: d, 10 bands):
    H = k^2/2m + alpha (L_x k_y - L_y k_x) + crystal field + Delta sigma.m + lam L.sigma."""
    L, H0 = _local_terms(Delta, lam, m, l, crystal_field)
    d = H0.shape[0]
    Id = np.eye(d)

    def H(k):
        k = np.asarray(k, float)
        kx, ky = k[..., 0, None, None], k[..., 1, None, None]
        return (kx ** 2 + ky ** 2) / (2 * mass) * Id + alpha * (L[0] * ky - L[1] * kx) + H0

    def dH(k):
        k = np.asarray(k, float)
        kx, ky = k[..., 0, None, None], k[..., 1, None, None]
        return [kx / mass * Id - alpha * L[1], ky / mass * Id + alpha * L[0]]

    return TQ.ContinuumModel(H, dH, 2, d, f"orbital ferromagnet (l = {l} x spin)",
                             dict(alpha=alpha, Delta=Delta, lam=lam, m=np.asarray(m, float), mass=mass, l=l))


def _rashba_hoppings(t, alpha, L, onsite):
    d = onsite.shape[0]
    hop = {(0, 0): onsite}
    for n, Lop, sgn in (((1, 0), L[1], -1.0), ((0, 1), L[0], +1.0)):       # sin k = (e^{ik} - e^{-ik}) / 2i
        M = -t * np.eye(d) + sgn * alpha * Lop / 2j
        hop[n] = M
        hop[(-n[0], -n[1])] = M.conj().T
    return hop


def orbital_ferromagnet_lattice(t=1.0, alpha=0.3, Delta=0.5, lam=0.1, m=(0.0, 0.0, 1.0), l=1, crystal_field=None):
    """Square-lattice version (a = 1): -2t (cos kx + cos ky) + alpha (L_x sin ky - L_y sin kx) + crystal field
    + Delta sigma.m + lam L.sigma (engines.torques.BlochTable); l = 1 (p) or 2 (d, crystal_field = 10Dq or the five
    orbital energies).  Near the band bottom it is orbital_ferromagnet with mass 1/2t."""
    L, H0 = _local_terms(Delta, lam, m, l, crystal_field)
    return TQ.BlochTable(_rashba_hoppings(t, alpha, L, H0), np.eye(2), f"square-lattice orbital ferromagnet (l = {l})")


def orbital_rashba_lattice(t=1.0, alpha=0.3, l=1, crystal_field=None):
    """Spinless orbital part of orbital_ferromagnet_lattice: -2t (cos kx + cos ky) + alpha (L_x sin ky - L_y sin kx)
    + crystal field on the real orbitals of the l shell."""
    L = orbital_operators(l)
    return TQ.BlochTable(_rashba_hoppings(t, alpha, L, np.diag(_crystal(l, crystal_field)).astype(complex)), np.eye(2),
                         f"square-lattice orbital Rashba (l = {l}, spinless)")


def orbital_rashba_continuum(alpha, mass=0.5, l=1, crystal_field=None):
    """Spinless continuum orbital Rashba model of an l shell (l = 1 is engines.torques.orbital_rashba)."""
    L = orbital_operators(l)
    cf = np.diag(_crystal(l, crystal_field)).astype(complex)
    n = 2 * l + 1

    def H(k):
        k = np.asarray(k, float)
        kx, ky = k[..., 0, None, None], k[..., 1, None, None]
        return (kx ** 2 + ky ** 2) / (2 * mass) * np.eye(n) + alpha * (L[0] * ky - L[1] * kx) + cf

    def dH(k):
        k = np.asarray(k, float)
        kx, ky = k[..., 0, None, None], k[..., 1, None, None]
        return [kx / mass * np.eye(n) - alpha * L[1], ky / mass * np.eye(n) + alpha * L[0]]

    return TQ.ContinuumModel(H, dH, 2, n, f"orbital Rashba (l = {l})", dict(alpha=alpha, mass=mass, l=l))


# ====================================================================================== response
def orbital_torque(make_model, m, grid, mu, T, Delta, efield=(1.0, 0.0), tau=1.0, gamma=None, charge=-1.0):
    """Torque and accumulations of an orbital x spin ferromagnet (make_model(m) -> model; p or d shell, from the
    model dimension).  Returns dict with boltzmann, intrinsic (torque 3-vectors, T = -Delta m x delta<sigma>, per
    area), FL/DL components of each (tau_FL, tau_DL; Boltzmann per tau as given by `tau`), dsigma_* and dL_*
    (3-vectors), and the conversion ratios eta_LS = delta<S_perp> / delta<L_perp> = (dsigma_perp / 2) . dL_perp /
    |dL_perp|^2 of both parts."""
    m = np.asarray(m, float) / np.linalg.norm(m)
    model = make_model(m)
    L, sig, _ = spin_orbital_operators(_shell(model.d))
    ops = {f"s{c}": sig[i] for i, c in enumerate("xyz")}
    ops.update({f"L{c}": L[i] for i, c in enumerate("xyz")})
    R = TQ.response(model, grid, ops, mu, T, efield, tau, gamma, charge)
    kb = "intra_gamma" if (gamma is not None and T == 0) else "boltzmann"
    ki = "inter_gamma" if gamma is not None else "intrinsic"
    out = {}
    E3 = np.zeros(3); E3[:len(efield)] = efield
    for part, key in (("boltzmann", kb), ("intrinsic", ki)):
        ds = np.array([R[f"s{c}"][key] for c in "xyz"])
        dL = np.array([R[f"L{c}"][key] for c in "xyz"])
        Tq = -Delta * np.cross(m, ds)
        fl, dl = TQ.torque_components(Tq, m, E3)
        Lp = dL - np.dot(dL, m) * m
        sp = ds - np.dot(ds, m) * m
        nL = np.dot(Lp, Lp)
        out[part] = Tq
        out[f"{part}_FL_DL"] = (fl, dl)
        out[f"dsigma_{part}"], out[f"dL_{part}"] = ds, dL
        out[f"eta_LS_{part}"] = float(0.5 * np.dot(sp, Lp) / nL) if nL > 0 else 0.0
    return out


def first_order_spin_density(orbital_model, grid, mu, T, Delta, lam, m=(0.0, 0.0, 1.0), efield=(1.0, 0.0)):
    """First-order (in lambda) Boltzmann spin density per tau (module text):
    (lambda / Delta) [delta<L_perp>_orb(mu - Delta) - delta<L_perp>_orb(mu + Delta)], from the spinless orbital model
    (engines.torques.response).  Returns dict(dsigma (3-vector), dL_up, dL_down (orbital Edelstein of the two spin
    sectors), torque = -Delta m x dsigma)."""
    m = np.asarray(m, float) / np.linalg.norm(m)
    Lp = orbital_operators(_shell(orbital_model.d))
    R = TQ.response(orbital_model, grid, {f"L{c}": Lp[i] for i, c in enumerate("xyz")},
                    np.array([mu - Delta, mu + Delta]), T, efield)
    up = np.array([R[f"L{c}"]["boltzmann_per_tau"][0] for c in "xyz"])
    dn = np.array([R[f"L{c}"]["boltzmann_per_tau"][1] for c in "xyz"])
    perp = lambda v: v - np.dot(v, m) * m
    ds = lam / Delta * (perp(up) - perp(dn))
    return dict(dsigma=ds, dL_up=up, dL_down=dn, torque=-Delta * np.cross(m, ds))


def _spinors(m):
    """Eigenvectors chi_s of sigma.m (s = +1, -1) and the spin matrix elements sig[b][s, s'] = chi_s^dag sigma_b chi_s'
    (index 0: s = +1, 1: s = -1)."""
    m = np.asarray(m, float) / np.linalg.norm(m)
    w, V = np.linalg.eigh(sum(m[b] * TQ.PAULI[b] for b in range(3)))
    chi = V[:, ::-1]                                                  # columns: s = +1, s = -1
    return [chi.conj().T @ P @ chi for P in TQ.PAULI]


def first_order_intrinsic(orbital_model, grid, mu, T, Delta, lam, m=(0.0, 0.0, 1.0), efield=(1.0, 0.0), charge=-1.0,
                          tol=1e-9, chunk=20000):
    """First-order (in lambda) intrinsic (interband, damping-like) spin density from the spinless orbital model h(k)
    (eigenpairs e_l, |l>; spin along m, E_ls = e_l + s Delta; V = lam L.sigma; module text):
        d<sigma_a>^(1) = 2q sum_k sum_{l,s} f(e_l + s Delta) { sum_{l' != l} Im[(T1 + T2) v_{l'l}] / (e_l - e_l')^2
                                                               + Im[sigma_a^{s,-s} (U1 + U2)] / 4 Delta^2 },
        T1 = sigma_a^{s,-s} lam L^(s)_{ll'} / (e_l' - e_l + 2 s Delta),
        T2 = [lam L^(s)_{l'l} / (e_l - e_l' + 2 s Delta)]^* sigma_a^{-s,s},
        U1 = sum_l'' v_{ll''} lam L^(s)_{l''l} / (e_l - e_l'' + 2 s Delta),
        U2 = sum_l'' [lam L^(-s)_{l''l} / (e_l - e_l'' - 2 s Delta)]^* v_{l''l},
    with L^(s) = sum_b L_b sigma_b^{-s,s} (the spin-flip part of L.sigma, |l s> -> |l'' -s>) and v = E.dh/dk.  The
    first group is the orbital interband response with spin-flipped (first-order) states, the second the spin
    precession pair (l s, l -s) with the first-order velocity.  Denominators with |x| < tol (band crossings) are
    dropped.  Returns dict(dsigma (3-vector), torque = -Delta m x dsigma)."""
    m = np.asarray(m, float) / np.linalg.norm(m)
    k, w = grid
    E = np.asarray(efield, float)
    Lb = orbital_operators(_shell(orbital_model.d))
    sg = _spinors(m)                                                  # sg[a][i, j], i, j = 0 (s = +), 1 (s = -)
    inv = lambda x: np.where(np.abs(x) > tol, 1.0 / np.where(np.abs(x) > tol, x, 1.0), 0.0)
    out = np.zeros(3)
    for sl in TQ._chunks(len(k), chunk):
        e, U = np.linalg.eigh(orbital_model.H(k[sl]))
        Ud = np.conj(np.swapaxes(U, -1, -2))
        dh = orbital_model.dH(k[sl])
        v = Ud @ sum(E[a] * dh[a] for a in range(orbital_model.dim) if E[a] != 0) @ U        # v[k, l, l']
        Le = [Ud @ M @ U for M in Lb]
        de = e[:, :, None] - e[:, None, :]                            # e_l - e_l'
        off = np.abs(de) > tol
        inv2 = np.where(off, 1.0 / np.where(off, de, 1.0) ** 2, 0.0)
        for s in (+1, -1):
            i, j = (0, 1) if s > 0 else (1, 0)                         # spin indices of s and -s
            Ls = sum(Le[b] * sg[b][j, i] for b in range(3))            # L^(s)_{l''l}: |l s> -> |l'' -s>
            Lms = sum(Le[b] * sg[b][i, j] for b in range(3))           # L^(-s)
            f = fermi(e + s * Delta, mu, T)
            A = lam * Ls * inv(-de + 2 * s * Delta)                    # [l, l'] -> lam L^(s)_{ll'} / (e_l' - e_l + 2s Delta)
            # U1_l = sum_l'' v_{l l''} lam L^(s)_{l'' l} / (e_l - e_l'' + 2s Delta)
            Bt = lam * Ls * inv(-de + 2 * s * Delta)                   # [l'', l]: e_l - e_l'' = -de[l'', l]
            U1 = np.einsum("kab,kba->ka", v, Bt)
            Bmt = lam * Lms * inv(-de - 2 * s * Delta)                 # [l'', l]: e_l - e_l'' - 2s Delta
            U2 = np.einsum("kba,kba->ka", np.conj(Bmt), v)
            for a in range(3):
                T1 = sg[a][i, j] * A                                   # [l, l']
                # T2[l, l'] = conj(lam L^(s)_{l'l} / (e_l - e_l' + 2s Delta)) sigma_a^{-s,s}
                T2 = np.conj(np.swapaxes(A, -1, -2)) * sg[a][j, i]
                c1 = np.sum(np.imag((T1 + T2) * np.swapaxes(v, -1, -2)) * inv2, axis=-1)   # v_{l'l}
                c2 = np.imag(sg[a][i, j] * (U1 + U2)) / (4 * Delta ** 2)
                out[a] += 2 * charge * np.sum(w[sl, None] * f * (c1 + c2))
    return dict(dsigma=out, torque=-Delta * np.cross(m, out))


def fermi_surface_LS(model, grid, mu, T):
    """Fermi-surface average <L.S> = <L.sigma>/2 (units of hbar^2): sum_kn (-f') <n|L.S|n> / sum_kn (-f'), the
    spin-orbit correlation R_FM of Lee et al. (2021) at the Fermi level of the model."""
    _, _, Ls = spin_orbital_operators(_shell(model.d))
    k, w = grid
    num = den = 0.0
    for sl in TQ._chunks(len(k), 20000):
        e, U = np.linalg.eigh(model.H(k[sl]))
        d = np.real(np.einsum("kan,ab,kbn->kn", U.conj(), Ls, U)) / 2
        fp = -TQ.fermi_derivative(e, mu, T) * w[sl, None]
        num += np.sum(fp * d); den += np.sum(fp)
    return num / den


# ====================================================================================== closed forms
def lande_conversion(l, j, s=0.5):
    """(c_S / c_L, <L.S>) of the multiplet j of an l shell: projected spin and orbital angular momentum
    P S P = c_S J, P L P = c_L J (Wigner-Eckart / Lande), <L.S> = [j(j+1) - l(l+1) - s(s+1)]/2 (units of hbar^2)."""
    J2, L2, S2 = j * (j + 1), l * (l + 1), s * (s + 1)
    cS, cL = (J2 + S2 - L2) / (2 * J2), (J2 + L2 - S2) / (2 * J2)
    return cS / cL, 0.5 * (J2 - L2 - S2)


def doublet_limit(alpha, Delta, lam, EF, mass=0.5, tau=1.0):
    """Large-lambda (> 0) limit with the Fermi level in the j = 1/2 doublet: the spin Rashba ferromagnet with
    alpha' = 2 alpha/3, Delta' = -Delta/3 at E_F' = E_F + 2 lambda.  Returns dict(tau_FL (Boltzmann, per tau
    times tau), tau_DL (intrinsic), alpha_eff, Delta_eff, EF_eff) for m = z, E = x, from
    engines.torques.rashba_closed_forms."""
    a, D, Ef = 2 * alpha / 3, -Delta / 3, EF + 2 * lam
    cf = TQ.rashba_closed_forms(a, D, Ef, mass, tau)
    m = np.array([0.0, 0.0, 1.0])
    ds_b = np.array([0.0, cf["sigma_y_boltzmann"], 0.0])
    ds_i = np.array([cf["sigma_x_intrinsic"], 0.0, 0.0])
    fl = TQ.torque_components(-D * np.cross(m, ds_b), m)[0]
    dl = TQ.torque_components(-D * np.cross(m, ds_i), m)[1]
    return dict(tau_FL=fl, tau_DL=dl, alpha_eff=a, Delta_eff=D, EF_eff=Ef)


# ====================================================================================== bilayer phenomenology
def thickness_factor(t_N, lam):
    """f = 1 - sech(t_N / lambda): share of a bulk Hall current that reaches a transparent sink at the face of a
    metal of thickness t_N with an open far face."""
    return 1.0 - 1.0 / math.cosh(t_N / lam)


def conversion_depth(C_FM, t_F, lambda_LF):
    """C_FM(t_F) = C_FM tanh(t_F / lambda_LF) (long-range orbital torque; Onsager partner of the orbital pumping
    ratio of experiments.orbital_pumping)."""
    return C_FM * math.tanh(t_F / lambda_LF)


def net_torque_conductivity(sigma_SH, sigma_OH, C_FM, t_N=math.inf, lambda_s=1.0, lambda_L=1.0):
    """sigma_net = sigma_SH f_s + C_FM sigma_OH f_L (Lee et al., Nat. Commun. 12, 6710 (2021); f_X = 1 for thick
    metals).  Returns dict(net, spin, orbital)."""
    fs = 1.0 if math.isinf(t_N) else thickness_factor(t_N, lambda_s)
    fL = 1.0 if math.isinf(t_N) else thickness_factor(t_N, lambda_L)
    sp, orb = sigma_SH * fs, C_FM * sigma_OH * fL
    return dict(net=sp + orb, spin=sp, orbital=orb)


def conversion_threshold(sigma_SH, sigma_OH, t_N=math.inf, lambda_s=1.0, lambda_L=1.0):
    """C_FM* at which sigma_net changes sign: -sigma_SH f_s / (sigma_OH f_L)."""
    fs = 1.0 if math.isinf(t_N) else thickness_factor(t_N, lambda_s)
    fL = 1.0 if math.isinf(t_N) else thickness_factor(t_N, lambda_L)
    return -sigma_SH * fs / (sigma_OH * fL)


def orbital_hall_profile(sigma_L, theta_OH_jc, t_N, lambda_L, G_interface=math.inf, n=201):
    """Orbital accumulation across the metal (thickness t_N, open far face at y = 0, the ferromagnet at y = t_N as a
    sink with interface conductance G_interface) with engines.accumulation.solve_stack: orbital channel conductivity
    sigma_L, source current theta_OH_jc (the bulk orbital Hall current), length lambda_L.  Returns dict(y, mu_L,
    j_L, injected = j_L at the interface, factor = injected / source)."""
    from . import accumulation as AC
    lay = AC.Layer(t_N, sigma_L, lambda_L, theta_OH_jc, name="orbital channel")
    prof = AC.solve_stack([lay], bottom=0.0, top=G_interface)
    y = np.linspace(0.0, t_N, n)
    inj = prof.face_values(1, -1)[1]
    return dict(y=y, mu_L=prof.phi(y), j_L=prof.current(y), injected=inj, factor=inj / theta_OH_jc)
