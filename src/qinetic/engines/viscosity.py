"""
Viscosity tensor of a two-dimensional quasiparticle gas (magnons first), in the conventions of
G. Saez and R. E. Troncoso, "Viscosity of two-dimensional magnon fluids" (in preparation), cited below as [ST]
(main text "MT", supplemental material "SM").

DEFINITIONS  (hbar = k_B = 1, lengths in the lattice unit, viscosities per unit area)
-----------
    <T_ij> = P delta_ij - eta_ijkl d_k v_l                                          [ST MT Eq. (const)]
The total stress is the strain generator of the affine deformation of the site lattice at fixed couplings (definition
D1 of SM): Pi_ij = sum_k Psi^dag k_j d_{k_i} H(k) Psi, with the Bloch phases of the TRUE site positions, i.e. the
covariant derivative D_i H of the package (QKTGrid.V).  The momentum is the crystal momentum hbar k, folded into the
Wigner-Seitz cell around Gamma.
    eta_ijkl = lim_{w->0} (i/w) [K^R_{ij,kl}(w) - K^R_{ij,kl}(0)]                    [ST MT Eq. (kubo)]

tau basis:  tau^0 = 1 (dilation), tau^1 = sigma_z, tau^2 = sigma_x (shears), tau^3 = i sigma_y (rotation),
            eta_AB = (1/4) tau^A_ij eta_ijkl tau^B_kl                                [ST MT, SM Sec. I]
Isotropic tensor (C_3 or C_6):
    eta_ijkl = zeta_B d_ij d_kl + eta (d_ik d_jl + d_il d_jk - d_ij d_kl) + eta_R e_ij e_kl
               + eta_x (d_ij e_kl + e_ij d_kl) + (eta_H/2) H_ijkl + eta_A (d_ij e_kl - e_ij d_kl)    [SM Eq. (iso)]
    so eta_xyxy = eta, eta_xxxy = eta_H, and eta_AB = [[zeta_B, eta_x+eta_A, 0, 0], [eta_x-eta_A, eta_R, 0, 0],
    [0, 0, eta, eta_H], [0, 0, -eta_H, eta]] in the order (0, 3, 1, 2).

WHAT IS HERE
------------
1. Tensor algebra: tau basis, the six isotropic coefficients.
2. Symmetry: magnetic Neumann principle (unitary g: eta = R^{x4} eta) and Onsager-Casimir relations (antiunitary
   g T: eta_ijkl = R R R R eta_klij) for any list of operations (qinetic.symmetry.magnetic_point_group or
   spin_point_group of a model, or the abstract 2D classes of point_group_2d).                [ST SM Sec. I]
3. Lattice band structure (any quadratic model of the package, QKTGrid: number-conserving, e.g. ferromagnets, or
   bosonic Bogoliubov, e.g. the Neel antiferromagnet in its reduced (a_k, b^dag_-k) or full BdG basis):
     * relaxation-time approximation (free particle-hole bubble with lifetime tau = 1/2 Gamma):
           eta_ijkl = tau beta sum_n int d^2k/(2pi)^2 n(1+n) gamma^ij_n gamma^kl_n,  gamma^ij = v_i p_j
                                                                                       [ST MT, Step 3]
     * intrinsic (interband, collisionless) part of the Kubo formula of free quasiparticles:
           eta_ijkl = -i sum_k sum_{n != m} (n_n - n_m) (Pi_ij)_nm (Pi_kl)_mn / (eps_n - eps_m)^2
                    = -sum_kn n_n Omega_n eps_ik k_j k_l     (Berry-curvature form)        [ST SM, Sec. odd viscosity]
   Bogoliubov models: the stress of the Nambu spinor, Pi_ij = (nambu) sum_k Psi^dag k_j D_{k_i}H Psi, in the
   para-unitary (Colpa) quasiparticle basis of K = eta H, with the signed energies L and the vacuum-subtracted Bose
   function sign(L) n(|L|) of the package (Matsumoto, Shindou and Murakami, PRB 89, 054420 (2014), for the
   bosonic Kubo formula in this form).  A hole band (L < 0) is the physical quasiparticle at -k with energy -L.
4. Two-magnon collisions: the linearized Uehling-Uhlenbeck equation of the lowest magnon band with the universal
   Born amplitude M = 2 g [1 + zeta x1.x2], solved in a Galerkin basis x^k e^{i l theta} of every angular channel:
           l = 2 shear:     eta   = eta_0 F_eta(z, zeta),  eta_0 = 2 hbar^3 k_B T / (m g^2)  [ST MT Eqs. (M)-(BEdim)]
           l = 0 bulk:      zeta_B = (lambda_L t)^2 eta_0 F_zeta(z, zeta)                     [ST MT Eq. (zetaB)]
           l = 4, 6 rotation: eta_R = (t/24)^2 eta_0 F_4 (square), t^4 [1/120 - (D/J)^2]^2 eta_0 F_6 (honeycomb)
                                                                                              [ST MT Eq. (etaR)]
   For any number-conserving lattice the sources of the l = 0 and l = 4, 6 channels are read from the lowest band
   (band_expansion: the isotropic k^4 term breaks scale invariance, the k^l cos(l theta) warping drives rotations),
   so the bulk and rotational viscosities follow from the model alone (collisional_viscosities).
5. Honeycomb ferromagnet with next-nearest-neighbour DMI: closed form of the intrinsic Hall viscosity, and the
   skew-scattering Hall viscosity from the third-order T matrix (dilute limit, functions g_0, g_1 computed here).
   The thermal weight of the Berry curvature (berry_thermal_weight) is the quantity of the comparison with
   Ferreiros and Vozmediano, PRB 97, 054404 (2018).
6. Kagome ferromagnet (nearest-neighbour DMI): intrinsic Hall viscosity in closed form, from Omega ~ k^2 near Gamma
   [ST SM Sec. Kagome]; eta_H_intrinsic_lowband gives it for any Omega ~ k^p.
"""
import itertools
from dataclasses import dataclass

import numpy as np
from scipy.special import zeta as _hurwitz_zeta

XY = "xy"

# ============================================================================ 1. tensor algebra
TAU = np.array([np.eye(2),                                   # 0: dilation
                [[1.0, 0.0], [0.0, -1.0]],                   # 1: shear sigma_z  (xx - yy)
                [[0.0, 1.0], [1.0, 0.0]],                    # 2: shear sigma_x  (xy + yx)
                [[0.0, 1.0], [-1.0, 0.0]]])                  # 3: rotation i sigma_y = epsilon
EPS = TAU[3]


def to_tau_basis(eta):
    """eta_AB = (1/4) tau^A_ij eta_ijkl tau^B_kl  (A, B = 0, 1, 2, 3 as in TAU)."""
    return 0.25 * np.einsum("aij,ijkl,bkl->ab", TAU, np.asarray(eta), TAU)


def from_tau_basis(etaAB):
    """Inverse of to_tau_basis: eta_ijkl = sum_AB eta_AB tau^A_ij tau^B_kl  (tr tau^A^T tau^B = 2 delta_AB)."""
    return np.einsum("ab,aij,bkl->ijkl", np.asarray(etaAB), TAU, TAU)


def isotropic_tensor(zeta_B=0.0, eta=0.0, eta_R=0.0, eta_x=0.0, eta_H=0.0, eta_A=0.0):
    """The general isotropic rank-4 tensor of [ST SM Eq. (iso)]."""
    d, e = np.eye(2), EPS
    dd = lambda A, B: np.einsum("ij,kl->ijkl", A, B)                     # noqa: E731
    Hs = (np.einsum("ik,jl->ijkl", e, d) + np.einsum("jl,ik->ijkl", e, d)
          + np.einsum("il,jk->ijkl", e, d) + np.einsum("jk,il->ijkl", e, d))
    shear = np.einsum("ik,jl->ijkl", d, d) + np.einsum("il,jk->ijkl", d, d) - dd(d, d)
    return (zeta_B * dd(d, d) + eta * shear + eta_R * dd(e, e) + eta_x * (dd(d, e) + dd(e, d))
            + 0.5 * eta_H * Hs + eta_A * (dd(d, e) - dd(e, d)))


def isotropic_coefficients(eta):
    """Read the six coefficients of [ST SM Eq. (iso)] from a tensor (exact when it is isotropic):
    zeta_B = eta_00, eta_R = eta_33, eta = (eta_11 + eta_22)/2, eta_x = eta^+_03, eta_A = eta^-_03, eta_H = eta^-_12."""
    A = to_tau_basis(eta)
    return dict(zeta_B=A[0, 0], eta=0.5 * (A[1, 1] + A[2, 2]), eta_R=A[3, 3], eta_x=0.5 * (A[0, 3] + A[3, 0]),
                eta_H=0.5 * (A[1, 2] - A[2, 1]), eta_A=0.5 * (A[0, 3] - A[3, 0]))


def anisotropy_residual(eta):
    """max |eta - isotropic part| / max |eta|: zero for a C_3- or C_6-symmetric tensor."""
    iso = isotropic_tensor(**isotropic_coefficients(eta))
    return float(np.max(np.abs(np.asarray(eta) - iso)) / max(np.max(np.abs(eta)), 1e-300))


# ============================================================================ 2. symmetry
@dataclass
class Op2D:
    """A 2D magnetic point-group operation: in-plane action R2 on polar vectors, theta = +1 (unitary) or -1 (with
    time reversal).  Anything with attributes R2 and theta works (e.g. qinetic.symmetry.Operation)."""
    R2: np.ndarray
    theta: int = 1
    name: str = ""


def _rot(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s], [s, c]])


MIRROR_X = np.array([[-1.0, 0.0], [0.0, 1.0]])               # x -> -x


def point_group_2d(n=1, mirror=None, rotation_primed=False, time_reversal=False):
    """Closure of the generators of a 2D magnetic class: C_n (primed, C_n T, if rotation_primed), a mirror x -> -x
    ('m' unitary, "m'" antiunitary, None) and the pure time reversal (time_reversal=True; equivalent to C_2z T,
    P T or sigma_h T in plane).  Returns a list of Op2D."""
    gens = [(_rot(360.0 / n), -1 if rotation_primed else 1)]
    if mirror is not None:
        gens.append((MIRROR_X, -1 if mirror == "m'" else 1))
    if time_reversal:
        gens.append((np.eye(2), -1))
    elems = [(np.eye(2), 1)]
    changed = True
    while changed:
        changed = False
        for (A, ta), (B, tb) in itertools.product(list(elems), gens):
            C, tc = A @ B, ta * tb
            if not any(np.allclose(C, D) and tc == td for D, td in elems):
                elems.append((C, tc)); changed = True
    return [Op2D(R, t) for R, t in elems]


def _swap():
    """(ij) <-> (kl) on the 16 components (index ijkl -> klij)."""
    P = np.zeros((16, 16))
    for i, j, k, l in itertools.product(range(2), repeat=4):
        P[((k * 2 + l) * 2 + i) * 2 + j, ((i * 2 + j) * 2 + k) * 2 + l] = 1.0
    return P


def symmetry_projector(ops):
    """Projector on the tensors allowed by Neumann's principle (unitary) and the Onsager-Casimir relations
    (antiunitary): the group average of  eta -> R^{x4} eta  (theta = +1)  and  eta -> R^{x4} swap(eta)  (theta = -1).
    The maps form a representation of the magnetic group (swap commutes with R^{x4} and squares to one), so the
    average is the projector on the invariant tensors."""
    S = _swap()
    mats = []
    for op in ops:
        R = np.asarray(op.R2, float)
        M = np.kron(np.kron(R, R), np.kron(R, R))
        mats.append(M if op.theta == 1 else M @ S)
    return np.mean(mats, axis=0)


def allowed_components(ops, symmetric_stress=False, tol=1e-9):
    """Free coefficients of eta_AB allowed by the operations.  Returns dict with
      'even', 'odd': lists of labels of the independent components eta^+_AB (A <= B) and eta^-_AB (A < B) that survive
      (a component is listed when it is not fixed to zero; linear relations between the listed components, e.g.
      eta_1 = eta_2 for C_3, are not spelled out: the free coefficients are counted by n_even and n_odd),
      'n_even', 'n_odd': the number of free even and odd coefficients (dimension of the allowed subspace),
      'basis': rows = an orthonormal basis of the allowed tensors (16 components, order ijkl).
    symmetric_stress=True restricts to eta_ijkl = eta_jikl = eta_ijlk (9 components; [ST SM Table counts], 'sym.')."""
    P = symmetry_projector(ops)
    S = _swap()
    if symmetric_stress:                                       # project on the symmetric-stress subspace too
        Sij = np.zeros((16, 16)); Skl = np.zeros((16, 16))
        for i, j, k, l in itertools.product(range(2), repeat=4):
            a = ((i * 2 + j) * 2 + k) * 2 + l
            Sij[((j * 2 + i) * 2 + k) * 2 + l, a] = 1.0
            Skl[((i * 2 + j) * 2 + l) * 2 + k, a] = 1.0
        Q = 0.25 * (np.eye(16) + Sij) @ (np.eye(16) + Skl)
        P = Q @ P @ Q
    out = {}
    for part, Pm in (("even", 0.5 * (np.eye(16) + S)), ("odd", 0.5 * (np.eye(16) - S))):
        u, s, vt = np.linalg.svd(P @ Pm)
        B = vt[s > 1e-8]
        out["n_" + part] = len(B)
        out[part + "_basis"] = B
        labels = []
        for A_, B_ in itertools.combinations_with_replacement(range(4), 2):
            if part == "odd" and A_ == B_:
                continue
            # the component eta^{+-}_AB of each basis tensor
            vals = [to_tau_basis(b.reshape(2, 2, 2, 2)) for b in B]
            comp = [0.5 * (v[A_, B_] + (1 if part == "even" else -1) * v[B_, A_]) for v in vals]
            if np.max(np.abs(comp), initial=0.0) > tol:
                labels.append(_label(part, A_, B_))
        out[part] = labels
    out["basis"] = np.vstack([out["even_basis"], out["odd_basis"]])
    return out


_NAMES = {("even", 0, 0): "zeta_B", ("even", 3, 3): "eta_R", ("even", 1, 1): "eta_1", ("even", 2, 2): "eta_2",
          ("even", 0, 3): "eta_x", ("odd", 0, 3): "eta_A", ("odd", 1, 2): "eta_H"}


def _label(part, A, B):
    return _NAMES.get((part, A, B), f"eta{'+' if part == 'even' else '-'}_{A}{B}")


# ============================================================================ 3. lattice band structure
def folded_k(g):
    """Crystal momenta of the grid folded into the Wigner-Seitz cell around Gamma (the momentum p = hbar k of a
    quasiparticle near Gamma).  On the zone boundary, where two or three images are equally short, the image with the
    largest |k.e| (e a fixed generic direction) is taken: a choice odd under k -> -k, so that a grid point and its
    partner -k (the PT partner of a magnon in the reduced (a_k, b^dag_-k) basis of an antiferromagnet) keep opposite
    momenta and the PT-forbidden components cancel exactly; physically these points carry only the weight e^{-E/k_B T}
    of the zone boundary."""
    k = g.k
    shifts = [n1 * g.b1 + n2 * g.b2 for n1, n2 in itertools.product(range(-2, 3), repeat=2)]
    nmin = np.min([np.sum((k - G) ** 2, -1) for G in shifts], axis=0)
    tol = 1e-9 * max(float(np.sum(np.asarray(g.b1) ** 2)), 1e-300)
    e = np.array([np.cos(0.3141), np.sin(0.3141)])
    best, score = np.zeros_like(k), np.full(k.shape[:-1], -1.0)
    for G in shifts:
        kk = k - G
        sc = np.abs(kk @ e)
        sel = (np.sum(kk ** 2, -1) <= nmin + tol) & (sc > score)
        best[sel] = kk[sel]; score = np.where(sel, sc, score)
    return best


def _check_number_conserving(g):
    """Kept for earlier code: every quadratic model of the package is supported now (number-conserving, or bosonic
    Bogoliubov in the reduced or full BdG basis).  Only a fermionic BdG (superconductor) is not: its stress needs the
    Nambu hole charge conjugation of fermions, which is not done here."""
    if not g.herm and g.stats.name != "bose":
        raise NotImplementedError("viscosity: fermionic Bogoliubov-de Gennes models (superconductors) are not "
                                  "implemented; number-conserving models and bosonic Bogoliubov models are")


def _occupations(g, T, mu, vacuum=False):
    """n(eps - mu) and n(1 +- n) = -T dn/d eps for every band of the grid (Bose or Fermi, from the species).
    Bosonic Bogoliubov: the vacuum-subtracted sign(L) n(|L|); vacuum=True restores the vacuum term of the hole bands,
    n_B(L) = -1 - n(|L|) for L < 0 (the zero-point part of an interband bubble)."""
    L = g.L - mu
    occ = g.stats.occ(L, T)
    if vacuum and g.stats.name == "bose" and not g.herm:
        occ = occ - (L < 0)
    return occ, -T * g.stats.docc_dE(L, T)


def stress_vertex(g):
    """P[i][j] = k_j D_{k_i} K(k) in the quasiparticle basis (bands n, m): the matrix of the total stress Pi_ij of
    [ST SM Eq. (stress)], with k folded into the Wigner-Seitz cell.  K = eta H, so for a Bogoliubov model this is the
    para-unitary (Colpa) representation of the stress of the Nambu spinor (the strain rescales every Bloch phase of
    H(k), particle and hole blocks alike).  Returns an array (2, 2, ..., d, d)."""
    _check_number_conserving(g)
    k = folded_k(g)
    Vt = [g.to_qp(g.V[i]) for i in (0, 1)]
    return np.array([[k[..., j, None, None] * Vt[i] for j in (0, 1)] for i in (0, 1)])


def conserved_charges(g, names=None, mu=0.0):
    """Per-band values of the collision invariants of the l = 0 channel, in the representation of the grid (a hole
    band L < 0 stands for the physical quasiparticle at -k, so an even charge enters with the sign of L):
        'energy' -> L - mu,   'number' -> 1 (number conserving) or sign(L) (Bogoliubov),
        'spin'   -> the S^z of the band, Re (T^-1 eta S^z T)_nn (needs a spin charge).
    Default: ('number', 'energy') for a number-conserving model; ('energy', 'spin') for a Bogoliubov magnet, whose
    magnon number is not conserved by the quadratic Hamiltonian (only the total S^z is), or ('energy',) without
    a spin charge."""
    if names is None:
        names = ("number", "energy") if g.herm else (("energy", "spin") if g.has_spin else ("energy",))
    out = []
    for nm in names:
        if nm == "energy":
            out.append(g.L - mu)
        elif nm == "number":
            out.append(np.ones_like(g.L) if g.herm else np.sign(g.L))
        elif nm == "spin":
            out.append(np.real(np.diagonal(g.to_qp(np.broadcast_to(g.Q, g.K.shape)), axis1=-2, axis2=-1)))
        else:
            raise ValueError(f"conserved charge {nm!r}: 'energy', 'number' or 'spin'")
    return out


def rta_tensor(g, T, tau, mu=0.0, project_conserved=True, conserved=None):
    """Relaxation-time viscosity of the band structure (free particle-hole bubble, lifetime tau = 1/(2 Gamma)):
        eta_ijkl = tau beta sum_n int d^2k/(2pi)^2 n(1+n) gamma^ij_n gamma^kl_n,   gamma^ij_n = v_{n,i} k_j.
    project_conserved: remove from gamma its projection on the collision invariants of the l = 0 channel
    (conserved_charges: number and energy, or energy and S^z for a Bogoliubov magnet; `conserved` overrides), with
    the weight n(1+n): the bulk-viscosity source of [ST SM Sec. Bulk viscosity].  It does not change the shear and
    rotation components of a C_3 or C_4 symmetric band.  Exactly degenerate bands (e.g. the two magnon branches of a
    PT-symmetric antiferromagnet in the full BdG basis) also contribute their off-diagonal intraband vertex.
    Per unit area."""
    P = stress_vertex(g)
    gam = np.array(np.real(np.diagonal(P, axis1=-2, axis2=-1)))    # (2, 2, ..., d): v_i k_j of every band
    _, nn = _occupations(g, T, mu)
    w = nn * g.meas * g.nambu / T
    if project_conserved:
        phis = conserved_charges(g, conserved, mu)
        G = np.array([[np.sum(w * a * b) for b in phis] for a in phis])
        for i, j in itertools.product(range(2), repeat=2):
            r = np.array([np.sum(w * gam[i, j] * a) for a in phis])
            c = np.linalg.lstsq(G, r, rcond=1e-12)[0]
            gam[i, j] = gam[i, j] - sum(ci * a for ci, a in zip(c, phis))
    gf, wf = gam.reshape(2, 2, -1), w.reshape(-1)
    eta = tau * np.einsum("ijp,klp->ijkl", gf * wf, gf)
    d = g.d
    deg = ~g.offmask & ~np.eye(d, dtype=bool)                       # degenerate partners n != m
    if np.any(deg):
        Pd = np.where(deg, P, 0.0).reshape(2, 2, -1, d, d)
        eta = eta + tau * np.real(np.einsum("ijpnm,klpmn,pn->ijkl", Pd, Pd, w.reshape(-1, d)))
    return eta


def xi_eta_quadratic(T, m, z):
    """Xi_eta = beta int_p n(1+n) (p_x p_y/m)^2 = m T^2 Li_2(z) / (2 pi) for a quadratic band (hbar = 1), so that
    the RTA shear viscosity is eta = tau Xi_eta  [ST SM Sec. Physical viscosity, tau_eta = eta / Xi_eta]."""
    return m * T ** 2 * polylog(2, z) / (2 * np.pi)


def intrinsic_tensor(g, T, mu=0.0, vacuum=False):
    """Interband (collisionless) part of the Kubo formula for free quasiparticles, all 16 components:
        eta_ijkl = -i sum_k sum_{n != m} (n_n - n_m) (Pi_ij)_nm (Pi_kl)_mn / (eps_n - eps_m)^2        (per area).
    The intraband (n = m) terms are the pinched, collision-limited part (rta_tensor or the Boltzmann solution).
    Bogoliubov models: the sum runs over the particle and hole bands of the para-unitary basis (signed energies);
    vacuum=True adds the zero-point (T = 0) part of the particle-hole (pair) terms, which the vacuum-subtracted
    occupations of the package leave out."""
    P = stress_vertex(g)
    nocc, _ = _occupations(g, T, mu, vacuum)
    dn = nocc[..., :, None] - nocc[..., None, :]
    den = np.where(g.offmask, g.Lqp, 1.0) ** 2
    W = np.where(g.offmask, dn / den, 0.0)
    d = g.d
    Pf, Wf = P.reshape(2, 2, -1, d, d), W.reshape(-1, d, d)                     # flatten the k grid
    eta = -1j * np.einsum("pnm,ijpnm,klpmn->ijkl", Wf, Pf, Pf) * g.meas * g.nambu
    scale = np.einsum("pnm,ijpnm->", np.abs(Wf), np.abs(Pf) ** 2) * g.meas * g.nambu     # size of the terms
    if np.max(np.abs(eta.imag)) > 1e-8 * max(np.max(np.abs(eta.real)), 1e-6 * scale, 1e-300):
        raise RuntimeError("intrinsic viscosity: imaginary part (should be real)")
    return eta.real


def intrinsic_tensor_berry(g, T, mu=0.0, vacuum=False):
    """The same from the band Berry curvature [ST SM Sec. odd viscosity]:
        eta_ijkl = -sum_kn n_n Omega_n eps_ik k_j k_l    (per area; Omega_n = -2 Im <d_x u_n | d_y u_n>);
    for a Bogoliubov model the sum runs over all bands of the para-unitary basis with the signed occupations."""
    from .kinetic import band_curvature
    _check_number_conserving(g)
    k = folded_k(g)
    nocc, _ = _occupations(g, T, mu, vacuum)
    Om = band_curvature(g)
    kf = k.reshape(-1, 2)
    M = np.einsum("pn,pj,pl->jl", (nocc * Om).reshape(len(kf), -1), kf, kf) * g.meas * g.nambu   # sum n Omega k_j k_l
    return -np.einsum("ik,jl->ijkl", EPS, M)


def berry_thermal_weight(g, T, mu=0.0):
    """C(T) = (1/2pi) sum_n int d^2k n_B(eps_n) Omega_n: the thermal weight of the Berry curvature (Ferreiros and
    Vozmediano, PRB 97, 054404 (2018), Eq. (26)); it tends to the Chern number of the occupied bands only when the
    whole band is populated."""
    from .kinetic import band_curvature
    nocc, _ = _occupations(g, T, mu)
    return float(np.sum(nocc * band_curvature(g)) * g.dA / (2 * np.pi))


def lowest_band_mass(model, h=1e-3):
    """Effective mass of the lowest band at Gamma, 1/m = d^2 eps / dk^2 (average of the x and y curvatures), and
    the anisotropy of the curvature (0 for C_3, C_4).  hbar = 1."""
    e0 = np.linalg.eigvalsh(model.H(np.zeros((1, 2))))[0, 0]
    c = []
    for d in (np.array([h, 0.0]), np.array([0.0, h])):
        ep = np.linalg.eigvalsh(model.H(np.array([d, -d])))[:, 0]
        c.append((ep[0] + ep[1] - 2 * e0) / h ** 2)
    return 2.0 / (c[0] + c[1]), (c[0] - c[1]) / (c[0] + c[1])


def universal_parameters(model, kappa_z, S):
    """Parameters of the universal two-magnon problem of the lowest band [ST MT Eqs. (Vlow), (M), (eta0)]:
        m (from the band), area per spin A_s = cell area / sites, contact coupling g = -2 kappa_z A_s,
        eta_0 / T = 2 / (m g^2)   (hbar = k_B = 1), and zeta / T = 1 / (2 S kappa_z).
    kappa_z: single-ion anisotropy of [ST] (-kappa_z (S^z)^2, kappa_z > 0 easy axis; the package's [anisotropy]
    K = -kappa_z)."""
    m, aniso = lowest_band_mass(model)
    A_s = model.lattice.cell_area / model.lattice.n
    gc = -2.0 * kappa_z * A_s
    return dict(m=m, mass_anisotropy=aniso, A_s=A_s, g=gc, eta0_over_T=2.0 / (m * gc ** 2),
                zeta_over_T=1.0 / (2.0 * S * kappa_z))


# ============================================================================ 4. two-magnon collisions (Galerkin)
def polylog(s, z):
    """Li_s(z) for 0 <= z <= 1 (series; Li_s(1) = zeta(s) for s > 1)."""
    z = float(z)
    if z == 0.0:
        return 0.0
    if z == 1.0:
        return float(_hurwitz_zeta(s, 1)) if s > 1 else np.inf
    if s == 1:
        return -np.log1p(-z)
    j = np.arange(1, 4000)
    if z > 0.95:                                     # slow series: use the Bose integral instead
        from scipy.integrate import quad
        from scipy.special import gamma
        f = lambda x: x ** (s - 1) / (np.exp(x) / z - 1.0)          # noqa: E731
        return quad(f, 0, np.inf, limit=200)[0] / gamma(s)
    return float(np.sum(z ** j / j ** s))


def square_lattice_vertex(k1, k2, k3, k4, J, kappa_z):
    """Symmetrized two-magnon vertex of the square-lattice ferromagnet (a = 1), H_4 = (1/2N) sum V a+ a+ a a:
        V_{12;34} = -2 kappa_z - (J/4) [ sum_{i=1,2} sum_{j=3,4} gamma(k_j - k_i) - sum_i gamma(k_i) ],
        gamma(k) = 2 (cos k_x + cos k_y)                                              [ST MT Eq. (Vsq)]"""
    gam = lambda k: 2 * (np.cos(k[..., 0]) + np.cos(k[..., 1]))          # noqa: E731
    ks = [np.asarray(k, float) for k in (k1, k2, k3, k4)]
    cross = sum(gam(ks[j] - ks[i]) for i in (0, 1) for j in (2, 3))
    return -2 * kappa_z - 0.25 * J * (cross - sum(gam(k) for k in ks))


def universal_amplitude(x1, x2, zeta, g):
    """On-shell Born amplitude between normalized two-magnon states, M = 2 g [1 + zeta x1.x2],
    x = p / sqrt(2 m k_B T), zeta = k_B T / (2 S kappa_z)                                  [ST MT Eq. (M)]"""
    return 2 * g * (1 + zeta * np.sum(np.asarray(x1) * np.asarray(x2), -1))


BASIS = (0, 1, 2, 3, 4, 5, 6, 8)                    # powers k of the Galerkin functions x^k sin 2theta [ST SM]
# Galerkin powers of every angular channel l (functions |x|^{k-l} x^l = x^k e^{i l theta}):
#   l = 0 (bulk): no 1 and x^2 (the number and energy zero modes), as the SM basis x^{1,3,4,5,6,8} [SM Table Fz];
#   l = 4, 6 (rotation): the SM bases x^{4,5,6,8,10} and x^{6,7,8,10,12} [SM Tables F4, F6]
BASES = {0: (1, 3, 4, 5, 6, 8), 2: BASIS, 4: (4, 5, 6, 8, 10), 6: (6, 7, 8, 10, 12)}
# extra functions x^l / (x^2 + c^2) (widths c): the bulk source does not vanish at x = 0 while the exchange rate of a
# soft magnon does, so the l = 0 solution is peaked at small x for zeta >> 1 [SM Sec. Bulk (c); the SM adds one such
# function; with c = 0.25, 0.5, 1 the SM Table Fz is reproduced to <= 3e-4 up to |zeta| = 4]
EXTRA = {0: (0.25, 0.5, 1.0)}


class MagnonGalerkin:
    """
    Reduced transport problem of [ST MT Eq. (BEdim), SM Sec. 'Dimensionless transport problem'] at fugacity z, in
    the angular channel l (l = 2: shear, the default; l = 0: bulk; l = 4, 6: rotation):
        n_1(1+n_1) S(x_1) e^{i l theta_1} = (1/2pi^2) int d^2x_2 int dphi/2pi w D_{12;34} Delta[X]_{12;34},
        w = (1 + zeta x_1.x_2)^2 = |M / 2g|^2,  D = n_1 n_2 (1+n_3)(1+n_4),  n(x) = 1/(z^-1 e^{x^2} - 1),
    x_{3,4} = (x_1 + x_2)/2 +- |x_1 - x_2|/2 e_phi.  Sources: S = x^l for l >= 1 (x^2 sin 2theta of the shear,
    x^4 sin 4theta and x^6 sin 6theta of the rotations [SM Secs. antisym, rot4]); for l = 0 the bulk source
    [x^4]_perp, x^4 minus its projection on the zero modes 1 and x^2 with the weight n(1+n) x dx [SM Sec. Bulk].
    Galerkin in psi_n = x^{k_n} e^{i l theta} (sin l theta for l > 0), plus x^l/(x^2 + c^2) e^{i l theta} for the widths
    c of `extra` (default EXTRA[l]: the bulk channel):
        b_m  = c_l int dx x^{k_m+1} n(1+n) S(x),   c_l = pi (l > 0) or 2 pi (l = 0),
        A_mn = (c_l / 8 pi^2) int x_1 dx_1 x_2 dx_2 dalpha dphi/2pi w D Re(Z_m Z_n^*),  Z_n = sum_i s_i |x_i|^{k_n-l} x_i^l
    (x_i as complex numbers, s = (+,+,-,-), the global rotation integrated exactly), A(zeta) = A0 + 2 zeta A1 +
    zeta^2 A2, and
        F = b^T A^{-1} b / (4 pi^2)   (= <S, C^-1 S> / 4 pi^2: F_eta, F_zeta, F_4, F_6 of [ST]),
        G = lim zeta^2 F = b^T A2^{-1} b / (4 pi^2).
    z = 0 is the dilute limit (b and A divided by z and z^2).  Quadrature: Gauss-Legendre in x = x_max u^p, periodic
    trapezoid in alpha and phi.  The angular grid converges slowest (the k = 0 function e^{2i theta} is not smooth
    where x_3 or x_4 passes through 0): F_eta(0+, 1) = 1.67518, 1.67471, 1.67456, 1.67454 for 32, 48, 80, 96 angles
    (SM: 1.6745); the radial grid is converged at 40 nodes.
    """

    def __init__(self, z, basis=None, n_radial=40, n_angle=64, x_max=7.0, p=3, l=2, extra=None, workers=None):
        self.workers = workers                      # processes of the radial sum in _build (parallel.pmap)
        if not 0.0 <= z < 1.0:
            raise ValueError("fugacity z must be in [0, 1) (normal phase, [ST SM] A1)")
        if l not in BASES and basis is None:
            raise ValueError(f"angular channel l = {l}: give the Galerkin powers (basis)")
        self.l = int(l)
        self.z, self.basis = float(z), tuple(BASES[self.l] if basis is None else basis)
        self.extra = tuple(EXTRA.get(self.l, ()) if extra is None else extra)
        if self.l == 0 and any(k in (0, 2) for k in self.basis):
            raise ValueError("bulk channel (l = 0): the powers 0 and 2 are zero modes (number, energy)")
        u, wu = np.polynomial.legendre.leggauss(n_radial)
        u = 0.5 * (u + 1.0); wu = 0.5 * wu
        self.x = x_max * u ** p
        self.wx = wu * x_max * p * u ** (p - 1)
        self.alpha = 2 * np.pi * np.arange(n_angle) / n_angle
        self.phi = 2 * np.pi * (np.arange(n_angle) + 0.5) / n_angle
        self._build()

    def _occ(self, x2):
        """n and 1+n of |x|^2 = x2 (dilute: n = e^{-x^2}, 1 + n = 1)."""
        if self.z == 0.0:
            return np.exp(-x2), np.ones_like(x2)
        e = self.z * np.exp(-x2)
        n = e / (1.0 - e)
        return n, 1.0 + n

    def _radial(self, r):
        """Radial parts f_n(r) of the basis: r^k for the powers, then r^l / (r^2 + c^2) for the extra functions."""
        r = np.asarray(r, float)
        return np.stack([r ** k for k in self.basis] + [r ** self.l / (r ** 2 + c ** 2) for c in self.extra], -1)

    def _Z(self, xc):
        """f_n(|x|) e^{i l theta} for every basis function (complex x); for l = 2 and k = 0 the function
        e^{2 i theta}."""
        r = np.abs(xc)
        rs = np.where(r > 1e-300, r, 1.0)
        ph = np.where(r > 1e-300, (xc / rs) ** self.l, 0.0 if self.l > 0 else 1.0)
        return self._radial(r) * ph[..., None]

    def source(self, x):
        """Radial source S(x): x^l (l >= 1), or [x^4]_perp (l = 0), on the radial grid's weight n(1+n) x dx."""
        x = np.asarray(x, float)
        if self.l > 0:
            return x ** self.l
        return x ** 4 - self._perp[0] - self._perp[1] * x ** 2

    def _build(self):
        x, wx, ks = self.x, self.wx, np.array(self.basis)
        n, n1p = self._occ(x ** 2)
        cl = np.pi if self.l > 0 else 2 * np.pi
        wr = wx * x * n * n1p                                            # weight n(1+n) x dx
        if self.l == 0:                                                  # [x^4]_perp: project out 1 and x^2
            phis = [np.ones_like(x), x ** 2]
            Gm = np.array([[np.sum(wr * a * b) for b in phis] for a in phis])
            self._perp = np.linalg.solve(Gm, [np.sum(wr * x ** 4 * a) for a in phis])
        self.b = cl * np.sum((wr * self.source(x))[:, None] * self._radial(x), 0)
        K = len(self.b)
        A = np.zeros((3, K, K))
        ca, ea = np.cos(self.alpha), np.exp(1j * self.alpha)
        eph = np.exp(1j * self.phi)
        dang = (2 * np.pi / len(self.alpha)) / len(self.phi)           # dalpha * (dphi / 2pi)
        x2c = x[:, None, None] * ea[None, :, None]                      # (r2, alpha, 1)
        Z2 = self._Z(x2c)
        n2, _ = self._occ(x[:, None, None] ** 2)
        cw = dang * cl / (8 * np.pi ** 2)
        xw = (wx * x)[:, None, None]
        cosr = x[:, None, None] * ca[None, :, None]

        def one(i):
            """Contribution of the radial node x_1 = x[i]: A[pw]_mn = sum_p w_p dot_p^pw Re(Z_pm Z_pn^*), as real
            products Re Z^T diag(w) Re Z + Im Z^T diag(w) Im Z (no (points, K, K) temporary)."""
            r1 = x[i]
            Xc = 0.5 * (r1 + x2c)
            q = 0.5 * np.abs(r1 - x2c)
            x3 = Xc + q * eph[None, None, :]
            x4 = Xc - q * eph[None, None, :]
            _, p3 = self._occ(np.abs(x3) ** 2)
            _, p4 = self._occ(np.abs(x4) ** 2)
            D = n[i] * n2 * p3 * p4                                      # (r2, alpha, phi)
            wt = ((wx[i] * r1) * xw * cw * D).ravel()
            Z = self._Z(np.array(r1 + 0j)) + Z2 - self._Z(x3) - self._Z(x4)   # (r2, alpha, phi, K)
            Zf = Z.reshape(-1, K)
            Zr, Zi = np.ascontiguousarray(Zf.real), np.ascontiguousarray(Zf.imag)
            dot = np.broadcast_to(r1 * cosr, D.shape).ravel()
            out = np.empty((3, K, K))
            w = wt
            for pw in range(3):
                out[pw] = (Zr.T * w) @ Zr + (Zi.T * w) @ Zi
                w = w * dot
            return out
        from .. import parallel
        nw = self.workers
        if nw is None and len(x) ** 2 * len(self.alpha) * len(self.phi) < 4_000_000:
            nw = 1                                        # small grids: a process pool costs more than it saves
        for part in parallel.pmap(one, list(range(len(x))), workers=nw):     # radial order: deterministic
            A += part
        self.A0, self.A1, self.A2 = A

    def matrix(self, zeta):
        return self.A0 + 2 * zeta * self.A1 + zeta ** 2 * self.A2

    @staticmethod
    def _solve(A, b):
        s = 1.0 / np.sqrt(np.abs(np.diag(A)))                            # diagonal rescaling
        return s * np.linalg.solve(A * s[:, None] * s[None, :], b * s)

    def F(self, zeta):
        """F(z, zeta) = <S, C^-1 S> / 4 pi^2: F_eta = eta / eta_0 for l = 2, F_zeta (l = 0), F_4, F_6."""
        return float(self.b @ self._solve(self.matrix(zeta), self.b) / (4 * np.pi ** 2))

    def G(self):
        """G(z) = lim_{zeta -> inf} zeta^2 F (exchange-only amplitude, w = (x1.x2)^2)."""
        return float(self.b @ self._solve(self.A2, self.b) / (4 * np.pi ** 2))

    def chi(self, zeta, x):
        """chi(x) of Phi = (hbar^5/m^2 g^2) chi(x) sin(l theta) (dilute: chi / z is returned for z = 0)."""
        c = self._solve(self.matrix(zeta), self.b)
        return self._radial(np.abs(np.asarray(x, float))) @ c

    def F_max(self, lo=0.3, hi=1.2, n=91):
        """max_zeta F(z, zeta) on a grid refined by a parabola through the best three points."""
        zs = np.linspace(lo, hi, n)
        Fs = np.array([self.F(s) for s in zs])
        i = int(np.clip(np.argmax(Fs), 1, n - 2))
        a, b_, c = np.polyfit(zs[i - 1:i + 2], Fs[i - 1:i + 2], 2)
        zt = -b_ / (2 * a)
        return float(self.F(zt)), float(zt)


def one_function_bound(zeta):
    """Dilute one-function lower bound F_eta(0+, zeta) >= 1/(1 - 2 zeta + 2 zeta^2)   [ST SM Eq. (bound)]."""
    return 1.0 / (1.0 - 2.0 * zeta + 2.0 * zeta ** 2)


C_L = {"square": 1.0, "honeycomb": 4.0 / 9.0, "kagome": 3.0 / 4.0, "triangular": 2.0}       # [ST MT Eq. (eta0)]


def eta0(T, J, S, kappa_z, c_L=1.0, a=1.0):
    """eta_0 = 2 hbar^3 k_B T/(m g^2) = c_L hbar J S k_B T/(a^2 kappa_z^2)   (a: nearest-neighbour distance)."""
    return c_L * J * S * T / (a ** 2 * kappa_z ** 2)


def fugacity(T, S, kappa_z, B=0.0, mu=0.0):
    """z = exp[-(B + (2S - 1) kappa_z - mu)/k_B T]  (Hartree shift 2 g n_mag neglected, as in [ST MT Fig. 2])."""
    return float(np.exp(-(B + (2 * S - 1) * kappa_z - mu) / T))


def shear_viscosity(T, J, S, kappa_z, B=0.0, c_L=1.0, a=1.0, mu=0.0, **grid):
    """eta(T, B) = eta_0 F_eta(z, k_B T / 2 S kappa_z)   [ST SM Eq. (Result)]; returns (eta, F, z, zeta)."""
    z = fugacity(T, S, kappa_z, B, mu)
    zeta = T / (2 * S * kappa_z)
    F = MagnonGalerkin(z, **grid).F(zeta)
    return eta0(T, J, S, kappa_z, c_L, a) * F, F, z, zeta


def temperature_of_maximum(J, S, kappa_z, B=0.0, c_L=1.0, a=1.0, T_lo=None, T_hi=None, n=9, tol=1e-3, **grid):
    """k_B T* of the maximum of eta(T) at fixed field: a scan refined by golden-section search down to
    tol * S kappa_z.  Returns (T*, eta(T*))."""
    T_lo = T_lo or 1.0 * S * kappa_z
    T_hi = T_hi or 2.6 * S * kappa_z
    f = lambda T: -shear_viscosity(T, J, S, kappa_z, B, c_L, a, **grid)[0]          # noqa: E731
    Ts = np.linspace(T_lo, T_hi, n)
    vals = [f(T) for T in Ts]
    i = int(np.clip(np.argmin(vals), 1, n - 2))
    lo, hi = Ts[i - 1], Ts[i + 1]
    gr = (np.sqrt(5) - 1) / 2
    c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
    fc, fd = f(c), f(d)
    while hi - lo > tol * S * kappa_z:
        if fc < fd:
            hi, d, fd = d, c, fc; c = hi - gr * (hi - lo); fc = f(c)
        else:
            lo, c, fc = c, d, fd; d = lo + gr * (hi - lo); fd = f(d)
    Tm = 0.5 * (lo + hi)
    return float(Tm), float(-f(Tm))


# ============================================================================ 4b. bulk and rotational channels
# Tables of the supplemental material of [ST]: rows z = 0+, 0.5, 0.8, 0.9; columns the zeta of each table.
SM_F_ZETA = dict(zeta=(0.0, 0.5, 1.0, 2.0, 4.0), z=(0.0, 0.5, 0.8, 0.9),          # [SM Table Fz], F(z, |zeta|)
                 F=((8.000, 6.071, 3.949, 1.962, 0.792), (6.979, 5.582, 3.852, 2.045, 0.874),
                    (5.812, 4.903, 3.614, 2.079, 0.957), (5.057, 4.397, 3.377, 2.048, 0.994)))
SM_F4 = dict(zeta=(0.0, 0.5, 1.0, 2.0, 4.0, -1.0), z=(0.0, 0.5, 0.8, 0.9),         # [SM Table F4]
             F=((6.857, 5.850, 3.385, 1.209, 0.317, 2.059), (4.036, 3.482, 2.131, 0.841, 0.237, 1.417),
                (2.239, 1.978, 1.288, 0.553, 0.170, 0.923), (1.553, 1.397, 0.951, 0.430, 0.138, 0.707)))
SM_F6 = dict(zeta=(0.0, 0.5, 1.0, 2.0, 4.0, -1.0), z=(0.0, 0.5, 0.8, 0.9),         # [SM Table F6]
             F=((185.79, 112.30, 51.30, 16.22, 4.305, 45.57), (109.57, 71.93, 35.36, 11.80, 3.208, 31.93),
                (60.46, 43.68, 23.64, 8.497, 2.390, 21.43), (41.57, 31.83, 18.45, 7.036, 2.036, 16.72)))
LAMBDA_L = {"square": 1 / 16, "honeycomb": 1 / 12, "kagome": 1 / 12, "triangular": 1 / 24}   # [ST MT Eq. (zetaB)]


def lowest_band_energy(model, k):
    """Lowest band of a number-conserving model at the k points k (shape (..., 2))."""
    eta = np.asarray(model.species.metric, float)
    if not np.allclose(eta, np.eye(eta.shape[0])):
        raise NotImplementedError("band expansion: number-conserving lowest band (ferromagnets) only")
    return np.linalg.eigvalsh(model.H(np.asarray(k, float)))[..., 0]


def band_expansion(model, k_max=0.3, n_k=14, n_theta=48, max_power=12):
    """
    Small-k expansion of the lowest band about Gamma, from its angular harmonics on rings |k| <= k_max:
        eps(k) = E_0 + k^2/2m + beta_4 k^4 + ... + sum_l beta_l k^l cos[l (theta - theta_l)] + ...
    (each harmonic F_l(k) of the ring is fitted by k^l (c_0 + c_1 k^2 + ...) up to k^max_power).  In the reduced
    variables x = p / sqrt(2 m k_B T) of the collision problem this gives the sources of the two channels that a
    quadratic band leaves empty [ST MT, 'Bulk and rotational viscosities']:
        bulk      sigma / k_B T = -lambda_T T [x^4]_perp,        lambda_T = -4 m^2 beta_4,
        rotation  sigma_R / k_B T = a_l T^{l/2 - 1} x^l sin l theta,   a_l = (l/2) beta_l (2m)^{l/2}
    (sigma_R = -(1/2) d_theta eps, the source of the stress Pi_[xy] of definition D1 [ST SM Sec. antisym]).  For the
    nearest-neighbour ferromagnets lambda_T JS = 1/16, 1/12, 1/24 (square, honeycomb, triangular) [MT Eq. (zetaB)].
    Returns dict(E0, m, beta4, lambda_T, mass_anisotropy, harmonics {l: (beta_l, theta_l)}, rotation {l: a_l},
    rotation_l: the lowest l in (4, 6) present (None if neither))."""
    E0 = float(lowest_band_energy(model, np.zeros((1, 2)))[0])
    ks = k_max * np.arange(1, n_k + 1) / n_k
    th = 2 * np.pi * np.arange(n_theta) / n_theta
    kv = ks[:, None, None] * np.stack([np.cos(th), np.sin(th)], -1)[None]
    E = lowest_band_energy(model, kv) - E0                                  # (n_k, n_theta)
    Fh = np.fft.fft(E, axis=1) / n_theta                                    # E = sum_l F_l(k) e^{i l theta}

    def fit(f, l):
        pw = np.arange(max(l, 2) if l % 2 == 0 else l, max_power + 1, 2)
        M = (ks[:, None] / k_max) ** pw[None, :]
        c = np.linalg.lstsq(M.astype(complex), np.asarray(f, complex), rcond=None)[0] / k_max ** pw
        return c
    c0 = fit(Fh[:, 0].real, 0).real
    c2, b4 = c0[0], c0[1]
    m = 1.0 / (2.0 * c2)
    harm = {}
    for l in (2, 3, 4, 5, 6):
        c = fit(Fh[:, l], l)[0]
        harm[l] = (2.0 * abs(c), -np.angle(c) / l)
    rot = {l: 0.5 * l * harm[l][0] * (2 * m) ** (0.5 * l) for l in (4, 6)}
    tiny = 1e-9 * c2
    rl = next((l for l in (4, 6) if harm[l][0] * k_max ** (l - 2) > tiny), None)
    return dict(E0=E0, m=m, beta4=b4, lambda_T=-4.0 * m ** 2 * b4, mass_anisotropy=harm[2][0] / c2,
                harmonics=harm, rotation=rot, rotation_l=rl)


def collisional_viscosities(model, T, kappa_z, S, mu=0.0, channels=("shear", "bulk", "rotation"), expansion=None,
                            eta0_over_T=None, grid=None, cache=None):
    """
    Shear, bulk and rotational viscosities of the magnon gas of a number-conserving model from two-magnon collisions
    (universal Born amplitude of the lowest band [ST MT Eq. (M)]), in the Galerkin solution of each channel:
        eta   = eta_0 F_eta(z, zeta),
        zeta_B = (lambda_T T)^2 eta_0 F_zeta(z, zeta),
        eta_R = (a_l T^{l/2-1})^2 eta_0 F_l(z, zeta)       (l = 4 square, 6 hexagonal; band_expansion),
    eta_0 = 2 hbar^3 k_B T / m g^2 (universal_parameters, or eta0_over_T * T), z = e^{-(E_0 - mu)/k_B T} (E_0: band
    minimum at Gamma, including field and anisotropy), zeta = k_B T / 2 S kappa_z.  On the honeycomb lattice this is
    lambda_T T = t/12 and a_6 T^2 = t^2 [1/120 - (D/J)^2] of [ST MT Eqs. (zetaB), (etaR)]; on the square lattice
    a_4 T = t/24.  grid: Galerkin quadrature (n_radial, n_angle, x_max); cache: a dict reused between calls
    (keys (z, l)).  Returns a dict with T, z, zeta, eta0 and, per channel, F_eta/eta, F_zeta/zeta_B, l_R/F_R/eta_R."""
    ex = expansion if expansion is not None else band_expansion(model)
    if eta0_over_T is None:
        eta0_over_T = universal_parameters(model, kappa_z, S)["eta0_over_T"]
    grid = dict(n_radial=32, n_angle=48) if grid is None else dict(grid)
    cache = {} if cache is None else cache
    z = float(np.exp(-(ex["E0"] - mu) / T))
    zeta = T / (2.0 * S * kappa_z)
    e0 = eta0_over_T * T

    def gal(l):
        key = (round(z, 15), l, tuple(sorted(grid.items())))
        if key not in cache:
            g = dict(grid)
            if l == 6:
                g.setdefault("x_max", 8.0)                 # x^12 sources: a longer radial range
            cache[key] = MagnonGalerkin(z, l=l, **g)
        return cache[key]
    out = dict(T=T, z=z, zeta=zeta, eta0=e0)
    if "shear" in channels:
        F = gal(2).F(zeta)
        out.update(F_eta=F, eta=e0 * F)
    if "bulk" in channels:
        F = gal(0).F(zeta)
        out.update(F_zeta=F, zeta_B=(ex["lambda_T"] * T) ** 2 * e0 * F)
    if "rotation" in channels and ex["rotation_l"] is not None:
        l = ex["rotation_l"]
        F = gal(l).F(zeta)
        out.update(l_R=l, F_R=F, eta_R=(ex["rotation"][l] * T ** (0.5 * l - 1)) ** 2 * e0 * F)
    return out


def bulk_viscosity(T, J, S, kappa_z, lam_L, B=0.0, c_L=1.0, a=1.0, mu=0.0, **grid):
    """zeta_B(T, B) = (lambda_L t)^2 eta_0 F_zeta(z, zeta), t = k_B T / JS   [ST MT Eq. (zetaB), SM Sec. Bulk];
    lam_L from LAMBDA_L.  Returns (zeta_B, F_zeta, z, zeta)."""
    z = fugacity(T, S, kappa_z, B, mu)
    zeta = T / (2 * S * kappa_z)
    F = MagnonGalerkin(z, l=0, **grid).F(zeta)
    return (lam_L * T / (J * S)) ** 2 * eta0(T, J, S, kappa_z, c_L, a) * F, F, z, zeta


def rotational_viscosity_square(T, J, S, kappa_z, B=0.0, a=1.0, mu=0.0, **grid):
    """eta_R = (t/24)^2 eta_0 F_4(z, zeta), c_L = 1   [ST SM Sec. 'Rotational viscosity of the square lattice']."""
    z, zeta = fugacity(T, S, kappa_z, B, mu), T / (2 * S * kappa_z)
    F = MagnonGalerkin(z, l=4, **grid).F(zeta)
    return (T / (J * S) / 24) ** 2 * eta0(T, J, S, kappa_z, 1.0, a) * F, F, z, zeta


def rotational_viscosity_honeycomb(T, J, S, kappa_z, D, B=0.0, a=1.0, mu=0.0, **grid):
    """eta_R = t^4 [1/120 - (D/J)^2]^2 eta_0 F_6(z, zeta), c_L = 4/9   [ST MT Eq. (etaR), SM Sec. antisym]."""
    z, zeta = fugacity(T, S, kappa_z, B, mu), T / (2 * S * kappa_z)
    g = dict(grid); g.setdefault("x_max", 8.0)
    F = MagnonGalerkin(z, l=6, **g).F(zeta)
    t = T / (J * S)
    return t ** 4 * (1 / 120 - (D / J) ** 2) ** 2 * eta0(T, J, S, kappa_z, C_L["honeycomb"], a) * F, F, z, zeta


# ============================================================================ 5. honeycomb closed forms
def eta_H_intrinsic_honeycomb(T, J, S, D, z, a=1.0):
    """eta_H^(0) = -(sqrt3/18pi) (hbar/a^2) (D/J) t^4 Li_4(z),  t = k_B T/JS;  eta^A(0) = -eta_H^(0).
    D: the DMI of [ST SM Eq. (d:eq:H)], whose lowest band has Chern number C_- = sgn D.          [ST MT Eq. (int)]"""
    t = T / (J * S)
    return -np.sqrt(3) / (18 * np.pi) / a ** 2 * (D / J) * t ** 4 * polylog(4, z)


def _skew_Q(x1, x2, x3, x4):
    """Q_0 and Q_1 of the imaginary (DMI-phase) part of the lowest-band vertex, [ST SM Eq. (d:eq:VI)] in reduced
    variables x = p / p_T (complex), with s_i = Re x_i^3 and alpha_i = Im x_i^3 (the lattice factors 3sqrt3/8 and
    1/24 are in the prefactor of Im mu):
        Q_0 = (sum_i s_i) Delta alpha + E T + E' T',   Q_1 = (sum_i s_i) Delta alpha,
        Delta alpha = alpha_3 + alpha_4 - alpha_1 - alpha_2,  E = -s_1 + s_2 + s_3 - s_4,  E' = s_1 - s_2 + s_3 - s_4,
        T = alpha(x_1 - x_4) + (alpha_2 + alpha_4 - alpha_1 - alpha_3)/2,
        T' = alpha(x_2 - x_4) + (alpha_1 + alpha_4 - alpha_2 - alpha_3)/2."""
    s = [np.real(x ** 3) for x in (x1, x2, x3, x4)]
    a = [np.imag(x ** 3) for x in (x1, x2, x3, x4)]
    Q1 = (s[0] + s[1] + s[2] + s[3]) * (a[2] + a[3] - a[0] - a[1])
    E, Ep = -s[0] + s[1] + s[2] - s[3], s[0] - s[1] + s[2] - s[3]
    T = np.imag((x1 - x4) ** 3) + 0.5 * (a[1] + a[3] - a[0] - a[2])
    Tp = np.imag((x2 - x4) ** 3) + 0.5 * (a[0] + a[3] - a[1] - a[2])
    return Q1 + E * T + Ep * Tp, Q1


class SkewScattering:
    """
    Skew-scattering Hall viscosity of the honeycomb ferromagnet, dilute limit [ST SM Sec. 'Collisional Hall
    viscosity'].  The third-order T matrix gives the rate an antisymmetric part A_{12;34}; in reduced units
    |M/2g|^2 = w is replaced by
        w_a = (lambda/2) <Im mu_{12;34} mu_{34;56} mu_{56;12}>_{phi'} = -(1/72) (D/JS) t^3 mu_0^2 <Q_{12;34} + Q_{34;56}
              + Q_{56;12}>_{phi'},    mu_0 = 1 + zeta x_1.x_2,   Q = Q_0 - (2 kappa_z / 3J) Q_1,
    (x_{5,6} = X +- q e_{phi'}: the on-shell intermediate pair), and to first order in the skew operator
        <Phi_xy, C_a Phi_c> = (1/2pi^2) int d^2x_1 d^2x_2 dphi/2pi w_a n_1 n_2 Phi_xy(x_1) [Phi_c(x_3) + Phi_c(x_4)],
    with Phi_xy = chi sin 2theta, Phi_c = chi cos 2theta the Born (Galerkin) solutions.  Then
        eta_H^sk = -(1/4) (D/JS) t^3 eta_0 [g_0(zeta) + (kappa_z/J) g_1(zeta)],
        g_0 = <.>_{Q_0} / 72 pi^2,   g_1 = <.>_{Q_1} / (-108 pi^2)       (D of [ST]: C_- = sgn D).
    Every piece is bilinear in the Galerkin coefficients and quadratic in zeta (mu_0^2), so the 6D integral is done
    once (x_1, x_2 on a polar grid, Gauss-Legendre in x = x_max u^2; trapezoid in phi and phi').
    """

    def __init__(self, galerkin=None, n_radial=16, n_angle=24, x_max=5.0):
        G = galerkin if galerkin is not None else MagnonGalerkin(0.0, n_radial=32, n_angle=32)
        if G.z != 0.0:
            raise ValueError("skew scattering: dilute limit only (z = 0 Galerkin), as in [ST]")
        self.G = G
        u, wu = np.polynomial.legendre.leggauss(n_radial)
        u = 0.5 * (u + 1.0); wu = 0.5 * wu
        x = x_max * u ** 2; wx = wu * x_max * 2 * u
        th = 2 * np.pi * np.arange(n_angle) / n_angle
        eph = np.exp(2j * np.pi * (np.arange(n_angle) + 0.5) / n_angle)
        ks = np.array(G.basis)

        def funcs(xc, cos):
            r, t = np.abs(xc), np.angle(xc)
            return r[..., None] ** ks * (np.cos(2 * t) if cos else np.sin(2 * t))[..., None]

        X = (x[:, None] * np.exp(1j * th)[None, :]).ravel()
        W = ((wx * x)[:, None] * (2 * np.pi / n_angle) * np.ones(n_angle)[None, :]).ravel()
        M = np.zeros((2, 3, len(ks), len(ks)))
        for i in range(len(X)):
            x1, x2 = X[i], X[:, None]
            Xc, q = 0.5 * (x1 + x2), 0.5 * np.abs(x1 - x2)
            x3, x4 = Xc + q * eph[None, :], Xc - q * eph[None, :]                  # final pair, phi
            x5 = Xc[..., None] + q[..., None] * eph[None, None, :]                 # intermediate pair, phi'
            x6 = Xc[..., None] - q[..., None] * eph[None, None, :]
            d = np.real(x1 * np.conj(x2)) * np.ones(x3.shape)                     # x_1.x_2
            qa = _skew_Q(x1, x2, x3, x4)
            qb = _skew_Q(x3[..., None], x4[..., None], x5, x6)
            qc = _skew_Q(x5, x6, np.broadcast_to(x1, x5.shape), np.broadcast_to(x2[..., None], x5.shape))
            loop = [qa[p] + np.mean(qb[p] + qc[p], -1) for p in (0, 1)]
            wgt = W[i] * W[:, None] * np.exp(-abs(x1) ** 2 - np.abs(x2) ** 2) / len(eph)
            fxy = funcs(np.array(x1), cos=False)                                   # (K,)
            fc = funcs(x3, cos=True) + funcs(x4, cos=True)                         # (N2, nphi, K)
            for p in (0, 1):
                for pw in range(3):
                    M[p, pw] += fxy[:, None] * np.einsum("ab,abl->l", wgt * loop[p] * d ** pw, fc)[None, :]
        self.M = M / (2 * np.pi ** 2)

    def g(self, zeta):
        """(g_0, g_1) at zeta (dilute)."""
        c = self.G._solve(self.G.matrix(zeta), self.G.b)
        co = (1.0, 2.0 * zeta, zeta ** 2)
        v = [sum(co[pw] * c @ self.M[p, pw] @ c for pw in range(3)) for p in (0, 1)]
        return float(v[0] / (72 * np.pi ** 2)), float(v[1] / (-108 * np.pi ** 2))

    def exchange_limit(self):
        """(lim zeta^2 g_0, lim zeta^2 g_1) for zeta -> infinity (exchange-only amplitude)."""
        c = self.G._solve(self.G.A2, self.G.b)
        return float(c @ self.M[0, 2] @ c / (72 * np.pi ** 2)), float(c @ self.M[1, 2] @ c / (-108 * np.pi ** 2))


# Skew-scattering functions of the dilute limit as tabulated in [ST SM Table d:tab:g].
SKEW_TABLE = dict(zeta=np.array([-2, -1, -0.5, 0, 0.25, 0.5, 0.63, 1, 2, 4, 8]),
                  g0=np.array([0.268, 0.664, 1.159, 1, -0.122, 1.564, 3.784, 5.797, 1.105, 0.170, 0.0343]),
                  g1=np.array([0.071, 0.198, 0.430, 1, 1.061, 1.021, 1.103, 1.029, 0.211, 0.0365, 0.0078]))


def eta_H_skew_honeycomb(T, J, S, D, kappa_z, skew=None):
    """eta_H^sk = -(1/4)(D/JS) t^3 eta_0 [g_0(zeta) + (kappa_z/J) g_1(zeta)]   [ST MT Eq. (sk)], eta_0 with
    c_L = 4/9.  g_0, g_1 from a SkewScattering instance (skew), or interpolated in the table of [ST SM]."""
    t, zeta = T / (J * S), T / (2 * S * kappa_z)
    if skew is not None:
        g0, g1 = skew.g(zeta)
    else:
        g0 = np.interp(zeta, SKEW_TABLE["zeta"], SKEW_TABLE["g0"])
        g1 = np.interp(zeta, SKEW_TABLE["zeta"], SKEW_TABLE["g1"])
    return -0.25 * (D / (J * S)) * t ** 3 * eta0(T, J, S, kappa_z, C_L["honeycomb"]) * (g0 + kappa_z / J * g1)


# ============================================================================ 6. kagome and general low-band forms
def eta_H_intrinsic_lowband(T, m, omega, power, z):
    """Intrinsic Hall viscosity of a dilute gas in a band eps = Delta + k^2/2m with Berry curvature
    Omega = omega k^power near Gamma (C_3 or C_4 symmetric):  eta_H = -hbar I / 4 [ST SM Sec. odd viscosity],
        I = int d^2k/(2pi)^2 n_B Omega k^2 = omega (2 m T)^s Gamma(s) Li_s(z) / (4 pi),   s = power/2 + 2.
    Honeycomb: power 4 (Li_4, t^4); kagome: power 2 (Li_3, t^3)."""
    from scipy.special import gamma
    s = 0.5 * power + 2.0
    I = omega * (2.0 * m * T) ** s * gamma(s) * polylog(s, z) / (4.0 * np.pi)
    return -0.25 * I


def eta_H_intrinsic_kagome(T, J, S, D, z, a=1.0):
    """eta_H^(0) = -eta^A(0) = -(1 / 36 sqrt3 pi) (hbar/a^2) (D/J) t^3 Li_3(z)   [ST MT, SM Sec. Kagome],
    from Omega_1 = (2 / 9 sqrt3) (D/J) a^2 (ka)^2 and eps_1 = Delta + JS (ka)^2 (a: nearest-neighbour distance;
    D: the DMI of [ST], for which the Chern numbers are (+1, 0, -1) at D > 0)."""
    t = T / (J * S)
    return -1.0 / (36 * np.sqrt(3) * np.pi) / a ** 2 * (D / J) * t ** 3 * polylog(3, z)
