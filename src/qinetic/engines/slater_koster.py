"""
Two-center Slater-Koster tight binding (s, p, d orbitals) of the cubic 3d ferromagnets bcc Fe and fcc Ni, with the
spin-polarized parameters of L. Shi and D. A. Papaconstantopoulos, PRB 70, 205101 (2004) ("modified Harrison"
theory: universal hopping prefactors, element- and spin-dependent onsite energies), and the atomic spin-orbit
coupling xi L.S, for the orbital torque / orbital-to-spin conversion of real d bands (engines.orbital_torque).

SLATER-KOSTER MATRIX ELEMENTS (J. C. Slater and G. F. Koster, Phys. Rev. 94, 1498 (1954))
-----------------------------------------------------------------------------------------
Real orbitals s; p_x, p_y, p_z; d_xy, d_yz, d_zx, d_x2-y2, d_3z2-r2 (the basis of orbital_torque.orbital_operators(2)).
Written with unit vectors e_i for p and the symmetric traceless unit tensors Q_a of the d orbitals (Q_xy = (e_x e_y +
e_y e_x)/sqrt2, ..., Q_x2-y2 = (e_x e_x - e_y e_y)/sqrt2, Q_z2 = (2 e_z e_z - e_x e_x - e_y e_y)/sqrt6), for the bond
direction n:
    E_ss = V_sss,   E_s,p_i = n_i V_sps,   E_s,d_a = sqrt(3/2) (n Q_a n) V_sds,
    E_p_i,p_j = n_i n_j V_pps + (delta_ij - n_i n_j) V_ppp,
    E_p_i,d_a = sqrt(3/2) n_i (n Q_a n) V_pds + sqrt2 [(Q_a n)_i - n_i (n Q_a n)] V_pdp,
    E_d_a,d_b = 3/2 (n Q_a n)(n Q_b n) V_dds + 2 [(Q_a n).(Q_b n) - (n Q_a n)(n Q_b n)] V_ddp
                + [Tr(Q_a Q_b) - 2 (Q_a n).(Q_b n) + 1/2 (n Q_a n)(n Q_b n)] V_ddd,
the reverse elements E_ba(n) = (-1)^(l_a + l_b) E_ab(n).  These are the entries of the Slater-Koster table (e.g.
E_xy,xy = 3 l^2 m^2 V_dds + (l^2 + m^2 - 4 l^2 m^2) V_ddp + (n^2 + l^2 m^2) V_ddd); tests compare a set of them.

HOPPINGS (W. A. Harrison, "Elementary Electronic Structure" (1999); Shi and Papaconstantopoulos 2004, Eq. (1))
------------------------------------------------------------------------------------------------------------------
    V_ll'm = eta_ll'm g_s hbar^2 / (m d^2)       (l, l' = s, p),
    V_ldm  = eta_ldm hbar^2 r_d^(3/2) / (m d^(7/2)),
    V_ddm  = eta_ddm hbar^2 r_d^3 / (m d^5),
with the modified universal prefactors eta of Table I, and per element and spin the onsite energies e_s, e_p, e_d (Ry),
g_s and r_d (bohr) of Table II (Fe: bcc, Ni: fcc, ferromagnetic spin up 'a' and spin down 'b').  Neighbours: bcc up
to the third shell, fcc up to the second (as fitted).  hbar^2/m = 2 Ry bohr^2.  Experimental lattice constants
(Kittel): bcc Fe a = 2.8665 A, fcc Ni a = 3.524 A; valence electrons 8 (Fe) and 10 (Ni) per atom.  The paper's
spin moments (Table III: TB 2.21 / 0.56 mu_B, experiment 2.22 / 0.61) are the check of this implementation.
The two spin channels have their own hoppings (g_s, r_d differ by spin): the exchange splitting is built in.

SPIN-ORBIT COUPLING AND THE ORBITAL OBSERVABLES
-----------------------------------------------
H = H_up + H_down + xi L.S on the p and d shells (xi the atomic 3d spin-orbit parameter, an input: Fe 60 meV,
Ni 100 meV are typical), basis index 2 orbital + spin as in engines.torques / orbital_torque, the magnetization
along m (the spin channels are quantized along m: up = parallel to the majority).  Observables:
  * spin moment N_up - N_down, orbital moment <L_m> per atom (mu_B, g_L = 1);
  * R_FM = <L.S> at the Fermi level (Fermi-surface average), the spin-orbit correlation of D. Lee, D. Go et al.,
    Nat. Commun. 12, 6710 (2021) (C_FM ~ R_FM: largest in Ni);
  * the orbital-to-spin conversion of a transverse orbital accumulation: the static response of S_perp and L_perp
    to an orbital field h coupling to L_perp (H -> H - h L_x for m = z),
        chi_AB = sum_k sum_nm F_nm A_nm B_mn,   F_nm = (f_n - f_m)/(E_m - E_n)  (-f'(E_n) for E_n = E_m),
    eta_LS = chi_{S_x L_x} / chi_{L_x L_x} (the injected orbital angular momentum and the spin it carries with it;
    the Fermi-surface (intraband) part and the full response).  This is the conversion efficiency C_FM of
    orbital_torque in the static limit (D. Go and H.-W. Lee, PRR 2, 013177 (2020)); Lee et al. (2021) find
    C_FM > 0 for Fe, Co and Ni, largest for Ni.
Units: eV (the Ry of the tables are converted), lengths in angstrom.
"""
import numpy as np

from . import torques as TQ
from .orbital_torque import orbital_operators

RY = 13.605693122994                 # eV
BOHR = 0.529177210903                # angstrom
HBAR2_M = 2.0                        # Ry bohr^2

# Table I of Shi and Papaconstantopoulos (2004): modified Harrison prefactors
ETA = dict(sss=-0.90, sps=1.44, pps=2.19, ppp=-0.03, sds=-3.12, pds=-4.26, pdp=2.08, dds=-21.22, ddp=12.60,
           ddd=-2.29)
ETA_HARRISON = dict(sss=-1.32, sps=1.42, pps=2.22, ppp=-0.63, sds=-3.16, pds=-2.95, pdp=1.36, dds=-16.2, ddp=8.75,
                    ddd=-2.39)
# Table II: e_s, e_p, e_d (Ry), g_s, r_d (bohr); ferromagnetic spin up / spin down
SHI2004 = {
    "Fe": dict(structure="bcc", a=2.8665, n_el=8, shells=3, moment=(2.21, 2.22),
               up=(0.87761, 0.84369, 0.02940, 0.94826, 1.33156), down=(0.84395, 0.88024, 0.19670, 0.93012, 1.43124)),
    "Ni": dict(structure="fcc", a=3.524, n_el=10, shells=2, moment=(0.56, 0.61),
               up=(0.45155, 0.69040, -0.04560, 0.72937, 1.22004), down=(0.46394, 0.70316, -0.00173, 0.73568, 1.24548)),
}
XI_3D = {"Fe": 0.060, "Ni": 0.100}   # eV, typical atomic 3d spin-orbit parameters (inputs)
SOURCE = "L. Shi and D. A. Papaconstantopoulos, PRB 70, 205101 (2004), Tables I-III"
ORBITALS = ("s", "x", "y", "z", "xy", "yz", "zx", "x2-y2", "z2")


# ====================================================================================== Slater-Koster blocks
def d_tensors():
    """Unit symmetric traceless tensors Q_a of (xy, yz, zx, x2-y2, z2)."""
    E = np.eye(3)
    o = lambda i, j: (np.outer(E[i], E[j]) + np.outer(E[j], E[i])) / np.sqrt(2)
    return np.array([o(0, 1), o(1, 2), o(2, 0), (np.outer(E[0], E[0]) - np.outer(E[1], E[1])) / np.sqrt(2),
                     (2 * np.outer(E[2], E[2]) - np.outer(E[0], E[0]) - np.outer(E[1], E[1])) / np.sqrt(6)])


_Q = d_tensors()


def sk_matrix(n, V):
    """9 x 9 two-center block <orbital at 0 | H | orbital at d> for the bond unit vector n and the integrals V
    (dict sss, sps, pps, ppp, sds, pds, pdp, dds, ddp, ddd); order ORBITALS."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    Qn = _Q @ n                                       # (5, 3): Q_a n
    nQn = Qn @ n                                      # (5,)
    M = np.zeros((9, 9))
    M[0, 0] = V["sss"]
    M[0, 1:4] = n * V["sps"]
    M[0, 4:] = np.sqrt(1.5) * nQn * V["sds"]
    M[1:4, 1:4] = np.outer(n, n) * V["pps"] + (np.eye(3) - np.outer(n, n)) * V["ppp"]
    M[1:4, 4:] = (np.sqrt(1.5) * np.outer(n, nQn) * V["pds"]
                  + np.sqrt(2) * (Qn.T - np.outer(n, nQn)) * V["pdp"])
    QQ = Qn @ Qn.T
    nn = np.outer(nQn, nQn)
    M[4:, 4:] = 1.5 * nn * V["dds"] + 2 * (QQ - nn) * V["ddp"] + (np.eye(5) - 2 * QQ + 0.5 * nn) * V["ddd"]
    # reverse elements: E_ba(n) = (-1)^(l_a + l_b) E_ab(n)
    l = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2])
    sign = (-1.0) ** (l[:, None] + l[None, :])
    low = np.tril_indices(9, -1)
    M[low] = (sign * M.T)[low]
    return M


def harrison_integrals(d, g_s, r_d, eta=None):
    """Two-center integrals (Ry) at distance d (bohr): V_ll'm = eta g_s hbar^2/(m d^2), V_ldm = eta hbar^2 r_d^1.5 /
    (m d^3.5), V_ddm = eta hbar^2 r_d^3 / (m d^5) (module text)."""
    eta = ETA if eta is None else eta
    out = {}
    for k, e in eta.items():
        nd = k[:2].count("d")
        if nd == 0:
            out[k] = e * g_s * HBAR2_M / d ** 2
        elif nd == 1:
            out[k] = e * HBAR2_M * r_d ** 1.5 / d ** 3.5
        else:
            out[k] = e * HBAR2_M * r_d ** 3 / d ** 5
    return out


def lattice(structure, a):
    """Primitive vectors (rows, angstrom) of bcc or fcc with cubic constant a."""
    if structure == "bcc":
        return 0.5 * a * np.array([[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]])
    if structure == "fcc":
        return 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    raise ValueError("structure: 'bcc' or 'fcc'")


def neighbour_shells(structure, a, n_shells):
    """[(distance, [(integer lattice coordinates, Cartesian vector), ...]), ...] of the first n_shells shells."""
    A = lattice(structure, a)
    rng = range(-4, 5)
    pts = []
    for i in rng:
        for j in rng:
            for k in rng:
                if i == j == k == 0:
                    continue
                v = np.array([i, j, k], float) @ A
                pts.append((round(float(np.linalg.norm(v)), 8), (i, j, k), v))
    dists = sorted({p[0] for p in pts})[:n_shells]
    return [(d, [(p[1], p[2]) for p in pts if p[0] == d]) for d in dists]


# ====================================================================================== models
def spin_channel_hoppings(element, spin, shells=None, eta=None):
    """{lattice coordinates: 9 x 9 block (eV)} of one spin channel ('up' or 'down') of SHI2004[element]."""
    p = SHI2004[element]
    es, ep, ed, gs, rd = p[spin]
    hop = {(0, 0, 0): np.diag([es] + [ep] * 3 + [ed] * 5) * RY}
    for d, vecs in neighbour_shells(p["structure"], p["a"], p["shells"] if shells is None else shells):
        V = harrison_integrals(d / BOHR, gs, rd, eta)
        for n, v in vecs:
            hop[n] = sk_matrix(v, V) * RY
    return hop


def spin_orbit_operators():
    """(L (3 matrices 9 x 9 on s, p, d), sigma (on spin)) in the orbital basis ORBITALS."""
    Lp = TQ.p_matrices()
    Ld = orbital_operators(2)
    L = []
    for k in range(3):
        M = np.zeros((9, 9), complex)
        M[1:4, 1:4] = Lp[k]
        M[4:, 4:] = Ld[k]
        L.append(M)
    return L


def operators():
    """(L, S, LS) on the 18-dim basis orbital x spin (index 2 orbital + spin): L, S lists of 3 (units of hbar),
    LS = sum_k L_k S_k."""
    L9 = spin_orbit_operators()
    L = [np.kron(M, np.eye(2)) for M in L9]
    S = [np.kron(np.eye(9), P / 2) for P in TQ.PAULI]
    return L, S, sum(L[k] @ S[k] for k in range(3))


def ferromagnet(element, xi=None, m=(0.0, 0.0, 1.0), shells=None, eta=None):
    """BlochTable (18 bands, eV, angstrom) of the ferromagnet: spin channels of SHI2004[element] quantized along m,
    plus xi L.S (xi in eV; None: XI_3D[element]; 0: no spin-orbit coupling)."""
    xi = XI_3D[element] if xi is None else xi
    m = np.asarray(m, float) / np.linalg.norm(m)
    up, dn = spin_channel_hoppings(element, "up", shells, eta), spin_channel_hoppings(element, "down", shells, eta)
    w, V = np.linalg.eigh(sum(m[k] * TQ.PAULI[k] for k in range(3)))
    Pup = np.outer(V[:, 1], V[:, 1].conj())                    # projector on spin parallel to m
    Pdn = np.outer(V[:, 0], V[:, 0].conj())
    L, S, LS = operators()
    hop = {n: np.kron(up[n], Pup) + np.kron(dn[n], Pdn) for n in up}
    hop[(0, 0, 0)] = hop[(0, 0, 0)] + xi * LS
    p = SHI2004[element]
    return TQ.BlochTable(hop, lattice(p["structure"], p["a"]), f"{p['structure']} {element} (Shi-Papaconstantopoulos)")


def spin_channel_model(element, spin, shells=None, eta=None):
    """One spin channel (9 bands) as a BlochTable (moments without spin-orbit coupling)."""
    p = SHI2004[element]
    return TQ.BlochTable(spin_channel_hoppings(element, spin, shells, eta), lattice(p["structure"], p["a"]),
                         f"{element} spin {spin}")


# ====================================================================================== observables
def _eig(model, k, chunk=4000):
    for sl in TQ._chunks(len(k), chunk):
        e, U = np.linalg.eigh(model.H(k[sl]))
        yield sl, e, U


def fermi_level(model, grid, n_el, T=0.01):
    """Chemical potential (eV) with n_el electrons per atom in the 18-band model (both spins)."""
    k, w = grid
    cell = 1.0 / np.sum(w)
    es = np.concatenate([e for _, e, _ in _eig(model, k)])
    ww = np.repeat(w * cell, es.shape[1]).reshape(es.shape)
    from scipy.optimize import brentq
    return brentq(lambda mu: float(np.sum(ww * TQ.fermi(es, mu, T))) - n_el, es.min() - 1, es.max() + 1, xtol=1e-12)


def spin_moments(element, N=24, T=0.01, shells=None, eta=None):
    """Spin moment (mu_B per atom) without spin-orbit coupling: the two channels filled to a common Fermi level with
    the element's valence electrons.  Returns dict(moment, mu, n_up, n_down)."""
    p = SHI2004[element]
    mods = [spin_channel_model(element, s, shells, eta) for s in ("up", "down")]
    grid = TQ.bz_grid(mods[0], N)
    k, w = grid
    cell = 1.0 / np.sum(w)
    es = [np.concatenate([e for _, e, _ in _eig(mm, k)]) for mm in mods]
    ww = np.repeat(w * cell, 9).reshape(-1, 9)
    from scipy.optimize import brentq
    count = lambda mu: sum(float(np.sum(ww * TQ.fermi(e, mu, T))) for e in es)
    mu = brentq(lambda x: count(x) - p["n_el"], -30, 60, xtol=1e-12)
    nu, nd = (float(np.sum(ww * TQ.fermi(e, mu, T))) for e in es)
    return dict(moment=nu - nd, mu=mu, n_up=nu, n_down=nd)


def observables(model, grid, mu, T, m=(0.0, 0.0, 1.0), perp=(1.0, 0.0, 0.0), tol=1e-9):
    """Spin and orbital moments, the Fermi-surface <L.S> (R_FM), and the static orbital-to-spin conversion of a
    transverse orbital field (module text).  Returns dict(spin_moment (2<S_m>), orbital_moment (<L_m>), LS_FS,
    LS_total (Fermi sea, per atom), chi_SL, chi_LL (full), chi_SL_FS, chi_LL_FS (intraband), eta_LS, eta_LS_FS)."""
    m = np.asarray(m, float) / np.linalg.norm(m)
    q = np.asarray(perp, float) / np.linalg.norm(perp)
    L, S, LS = operators()
    Lm = sum(m[i] * L[i] for i in range(3))
    Sm = sum(m[i] * S[i] for i in range(3))
    Lq = sum(q[i] * L[i] for i in range(3))
    Sq = sum(q[i] * S[i] for i in range(3))
    k, w = grid
    cell = 1.0 / np.sum(w)
    acc = dict(S=0.0, L=0.0, LS_sea=0.0, LS_fs=0.0, fs=0.0, cSL=0.0, cLL=0.0, cSL_fs=0.0, cLL_fs=0.0)
    for sl, e, U in _eig(model, k):
        Ud = np.conj(np.swapaxes(U, -1, -2))
        f = TQ.fermi(e, mu, T)
        fp = -TQ.fermi_derivative(e, mu, T)
        wk = w[sl, None] * cell
        dia = lambda M: np.real(np.einsum("kan,ab,kbn->kn", U.conj(), M, U))
        acc["S"] += np.sum(wk * f * dia(Sm))
        acc["L"] += np.sum(wk * f * dia(Lm))
        lsd = dia(LS)
        acc["LS_sea"] += np.sum(wk * f * lsd)
        acc["LS_fs"] += np.sum(wk * fp * lsd)
        acc["fs"] += np.sum(wk * fp)
        Lk, Sk = Ud @ Lq @ U, Ud @ Sq @ U
        de = e[:, None, :] - e[:, :, None]                       # E_m - E_n  [n, m]
        df = f[:, :, None] - f[:, None, :]                       # f_n - f_m
        deg = np.abs(de) < tol
        F = np.where(deg, fp[:, :, None] * np.ones_like(de), df / np.where(deg, 1.0, de))
        intra = deg
        AB = lambda A, B: np.real(A * np.swapaxes(B, -1, -2))   # Re A_nm B_mn
        sl_ = AB(Sk, Lk)
        ll_ = AB(Lk, Lk)
        acc["cSL"] += np.sum(wk[:, :, None] * F * sl_)
        acc["cLL"] += np.sum(wk[:, :, None] * F * ll_)
        acc["cSL_fs"] += np.sum(wk[:, :, None] * np.where(intra, F, 0.0) * sl_)
        acc["cLL_fs"] += np.sum(wk[:, :, None] * np.where(intra, F, 0.0) * ll_)
    return dict(spin_moment=2 * acc["S"], orbital_moment=acc["L"], LS_FS=acc["LS_fs"] / acc["fs"],
                LS_total=acc["LS_sea"], chi_SL=acc["cSL"], chi_LL=acc["cLL"], chi_SL_FS=acc["cSL_fs"],
                chi_LL_FS=acc["cLL_fs"], eta_LS=acc["cSL"] / acc["cLL"], eta_LS_FS=acc["cSL_fs"] / acc["cLL_fs"],
                dos_FS=acc["fs"])
