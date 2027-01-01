"""
The full magnon Hamiltonian of yttrium iron garnet (YIG, Y3Fe5O12): the 20 Fe3+ spins (S = 5/2) of the primitive bcc
cell, isotropic exchange up to the sixth neighbour shell, Zeeman energy and the dipolar gap of the uniform mode, in
linear spin-wave theory (LSWT) with the collinear Bogoliubov machinery of engines.magnon_interactions
(AntiferromagnetQuartic, three-dimensional; Colpa diagonalization of engines.diagonalize).

Structure.  Space group Ia-3d (No. 230), cubic lattice constant a = 12.376 A.  Fe(a) on 16a (octahedral oxygen cages,
site symmetry -3): all combinations of {0, 1/2} and of {1/4, 3/4}; Fe(d) on 24d (tetrahedral, -4): the cyclic
permutations of (3/8, 0, 1/4), (1/8, 0, 3/4), (5/8, 0, 3/4), (7/8, 0, 1/4) and their I-centred copies (atomic
positions of Xie et al., PRB 95, 014423 (2017), Table I).  Primitive bcc vectors a1 = a/2 (-1, 1, 1), a2 = a/2 (1, -1, 1),
a3 = a/2 (1, 1, -1); 12 d and 8 a spins per primitive cell (sites 0-11 d, 12-19 a).  Ferrimagnetic order: the 12 d
spins up (sigma = +1, the majority), the 8 a spins down; net spin 4 x 5/2 = 10 per cell.

Exchange (each physical bond once, H = sum_bonds J S_i . S_j, J > 0 antiferromagnetic; the convention of SpinW used
by Princep et al., in which the "Saga of YIG" model reads J_ad = 6.87 meV).  Shells, in order of distance:
    J1  a-d  sqrt(5)/8 a = 3.46 A   (6 per a, 4 per d)
    J2  d-d  sqrt(6)/8 a = 3.79 A   (4 per d)
    J3a a-a  sqrt(3)/4 a = 5.36 A   (6 per a)  bond point group C2 (a different Fe-O-Fe path)
    J3b a-a  sqrt(3)/4 a = 5.36 A   (2 per a)  along the threefold axis of the a site (bond point group D3)
    J4  a-d  sqrt(13)/8 a = 5.58 A
    J5  d-d  sqrt(14)/8 a = 5.79 A
    J6  a-a  a/2 = 6.19 A
The J3a / J3b split follows A. J. Princep et al., npj Quantum Mater. 2, 63 (2017), text and Supplementary Fig. S1: the
eight a-a bonds of length sqrt(3)/4 a lie along <111>; the two along the local threefold axis of the a site (the
axis that maps its six J1 neighbours onto themselves under a 120 degree rotation) are J3b, the other six J3a.
shells() checks that every named shell is a single orbit (same environment signature) and that the shell list up to
6.2 A has exactly these seven orbits.  Values (meV): PRINCEP_2017 (Table 1 of Princep et al., inelastic neutron
scattering over the whole zone) and SAGA_1993 (the model of V. Cherepanov, I. Kolokolov and V. L'vov, Phys. Rep. 229,
81 (1993), as listed in the same Table 1: J_ad = 6.87, J_dd = 2.3, J_aa = 0.65 meV).

Field and dipolar gap.  Zeeman -B_z sum S^z with B_z = hbar gamma_e B_eff along the net spin: a magnon of spin
S^z = -1 (the 12 "alpha" bands, which include the acoustic mode) is raised by B_z, one of S^z = +1 (the 8 "beta"
bands, opposite chirality) lowered.  The magnetic dipolar interaction is kept only through its effect on the uniform
mode of an in-plane magnetized film: B_eff = sqrt(B (B + mu0 Ms)), so that the acoustic branch starts at the Kittel
energy hbar gamma sqrt(B (B + mu0 Ms)) (in a collinear ferrimagnet the k = 0 acoustic mode is the uniform precession at
exactly B_z).  The k-dependent and anisotropic dipolar dispersion (scale mu0 Ms hbar gamma ~ 0.02 meV) and the
ellipticity are left out: they matter below ~0.1 K, not for thermal magnons.

Chirality.  In the reduced Bogoliubov basis psi = (a_d, b^dag_a) with metric eta = diag(sigma) every eigenvector t of
K = eta h has t^dag eta t = +1 (an alpha magnon: S^z = -1, precession in the sense of the uniform mode, "+") or -1
(a beta magnon: S^z = +1, the opposite chirality); spin_per_band returns -t^dag eta t from the eigenvectors and
sublattice_weights the d and a weights (w_d - w_a = t^dag eta t).

Units: meV, A, 1/A (Cartesian k).  hbar gamma_e = 0.115886 meV/T (gamma_e = 1.76085963e11 1/(s T)).
"""
from dataclasses import dataclass, field
import math

import numpy as np
from scipy.constants import hbar as HBAR, e as E_CHARGE, k as K_B

__all__ = ["A_YIG", "S_FE", "PRINCEP_2017", "SAGA_1993", "conventional_sites", "primitive_cell", "shells",
           "YIGGarnet", "bz_boundary_distance", "bz_faces", "fold_bz", "HBAR_GAMMA_MEV"]

A_YIG = 12.376                                  # A, cubic lattice constant
S_FE = 2.5                                      # Fe3+ spin
GAMMA_E = 1.76085963e11                         # 1/(s T)
MEV = 1e-3 * E_CHARGE                           # J
HBAR_GAMMA_MEV = HBAR * GAMMA_E / MEV           # meV/T (= g mu_B with g = 2.0023)

# exchange constants (meV), each physical bond once, H = sum J S_i . S_j
PRINCEP_2017 = {"J1": 6.8, "J2": 0.52, "J3a": 0.0, "J3b": 1.1, "J4": -0.07, "J5": 0.47, "J6": -0.09, "J6dd": 0.0}
SAGA_1993 = {"J1": 6.87, "J2": 2.3, "J3a": 0.65, "J3b": 0.65, "J4": 0.0, "J5": 0.0, "J6": 0.0, "J6dd": 0.0}

_SHELL_DEF = (("J1", "ad", math.sqrt(5) / 8), ("J2", "dd", math.sqrt(6) / 8), ("J3", "aa", math.sqrt(3) / 4),
              ("J4", "ad", math.sqrt(13) / 8), ("J5", "dd", math.sqrt(14) / 8), ("J6", "aa", 0.5), ("J6dd", "dd", 0.5))


def conventional_sites():
    """Fractional coordinates (conventional cubic cell) of the 16 Fe(a) and 24 Fe(d) sites: (a, d) arrays."""
    a = [(x, y, z) for x in (0.0, 0.5) for y in (0.0, 0.5) for z in (0.0, 0.5)]
    a += [(x, y, z) for x in (0.25, 0.75) for y in (0.25, 0.75) for z in (0.25, 0.75)]
    base = [(3 / 8, 0.0, 1 / 4), (1 / 8, 0.0, 3 / 4), (5 / 8, 0.0, 3 / 4), (7 / 8, 0.0, 1 / 4)]
    d = []
    for (x, y, z) in base:
        for p in ((x, y, z), (z, x, y), (y, z, x)):
            d.append(p)
            d.append(tuple((c + 0.5) % 1.0 for c in p))
    return np.array(a), np.array(d)


def primitive_cell(a=A_YIG):
    """(A, positions, kind, sigma): primitive bcc vectors (rows, A), the 20 Cartesian Fe positions (A), 'd' or 'a'
    per site (d first) and the classical directions sigma (+1 d, -1 a)."""
    A = 0.5 * a * np.array([[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]])
    fa, fd = conventional_sites()
    Ainv = np.linalg.inv(A.T)
    out, kind = [], []
    for name, F in (("d", fd), ("a", fa)):
        seen = []
        for f in F:
            p = np.mod(Ainv @ (f * a) + 1e-9, 1.0) - 1e-9               # primitive fractional coordinates
            if not any(np.allclose(p, q, atol=1e-6) for q in seen):
                seen.append(p)
        for p in seen:
            out.append(A.T @ p)
            kind.append(name)
    pos = np.array(out)
    sigma = np.array([1 if k == "d" else -1 for k in kind])
    return A, pos, kind, sigma


def _neighbours(A, pos, i, rmax, nmax=2):
    """[(j, R, d)] for every site j in cell R (|R_c| <= nmax) within rmax of site i (cell 0), no on-site term."""
    out = []
    rng = range(-nmax, nmax + 1)
    for n1 in rng:
        for n2 in rng:
            for n3 in rng:
                R = (n1, n2, n3)
                shift = np.array(R, float) @ A
                d = pos + shift - pos[i]
                r = np.linalg.norm(d, axis=1)
                for j in np.flatnonzero((r < rmax) & (r > 1e-6)):
                    out.append((int(j), R, d[j]))
    return out


def _rotate(v, n, ang):
    n = n / np.linalg.norm(n)
    c, s = math.cos(ang), math.sin(ang)
    return v * c + np.cross(n, v) * s + np.outer(v @ n, n) * (1 - c)


def threefold_axis(A, pos, kind, i, a=A_YIG):
    """Unit vector of the threefold axis of an a site: the <111> direction about which a 120 degree rotation maps the
    six J1 (d) neighbour vectors onto themselves."""
    r1 = math.sqrt(5) / 8 * a
    nb = np.array([d for j, R, d in _neighbours(A, pos, i, r1 + 0.01) if kind[j] == "d"])
    found = []
    for n in ((1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)):
        n = np.array(n, float) / math.sqrt(3)
        rot = _rotate(nb, n, 2 * math.pi / 3)
        if all(np.min(np.linalg.norm(nb - x, axis=1)) < 1e-6 for x in rot):
            found.append(n)
    if len(found) != 1:
        raise RuntimeError(f"a site {i}: {len(found)} threefold axes among its J1 neighbours (expected one)")
    return found[0]


def _cloud(A, pos, nmax=3):
    """Cartesian positions (M, 3) and site indices (M,) of every Fe in the cells |R_c| <= nmax."""
    Rs = np.array(list(np.ndindex(2 * nmax + 1, 2 * nmax + 1, 2 * nmax + 1)), float) - nmax
    P = (Rs @ A)[:, None, :] + pos[None]
    return P.reshape(-1, 3), np.tile(np.arange(len(pos)), len(Rs))


def _signature(A, pos, kind, i, j, R, rc=6.5, cloud=None):
    """Environment signature of the bond (i in cell 0, j in cell R): sorted (min, max) distances of every Fe within rc
    of both ends, with its kind; equal for symmetry-equivalent bonds (also with the ends swapped)."""
    P, idx = _cloud(A, pos) if cloud is None else cloud
    ri, rj = pos[i], pos[j] + np.array(R, float) @ A
    di, dj = np.linalg.norm(P - ri, axis=1), np.linalg.norm(P - rj, axis=1)
    sel = (di < rc) & (dj < rc) & (di > 1e-6) & (dj > 1e-6)
    lo, hi = np.round(np.minimum(di, dj)[sel], 3), np.round(np.maximum(di, dj)[sel], 3)
    return tuple(sorted(zip(lo.tolist(), hi.tolist(), [kind[x] for x in idx[sel]])))


def shells(a=A_YIG, rmax=6.25, with_signatures=False):
    """
    Every physical Fe-Fe bond up to rmax (each once: i < j, or i = j with the first nonzero R component positive) of
    the primitive cell, labelled by the shells of the module text.  Returns a list of dicts (i, j, R, d, r, pair,
    label) and, with with_signatures=True, also {label: number of distinct environment signatures} (1 = one orbit).
    """
    A, pos, kind, sigma = primitive_cell(a)
    axes = {i: threefold_axis(A, pos, kind, i, a) for i in range(len(pos)) if kind[i] == "a"}
    out = []
    for i in range(len(pos)):
        for j, R, d in _neighbours(A, pos, i, rmax):
            if j < i or (j == i and next(x for x in R if x != 0) < 0):
                continue
            r = float(np.linalg.norm(d))
            pair = "".join(sorted((kind[i], kind[j])))
            label = None
            for name, p, x in _SHELL_DEF:
                if p == pair and abs(r - x * a) < 1e-3:
                    label = name
            if label is None:
                label = f"{pair}:{r:.3f}"
            if label == "J3":
                label = "J3b" if abs(abs(d @ axes[i]) / r - 1) < 1e-6 else "J3a"
            out.append(dict(i=i, j=j, R=R, d=d, r=r, pair=pair, label=label))
    if not with_signatures:
        return out
    sigs = {}
    cloud = _cloud(A, pos)
    for b in out:
        sigs.setdefault(b["label"], set()).add(_signature(A, pos, kind, b["i"], b["j"], b["R"], cloud=cloud))
    return out, {k: len(v) for k, v in sigs.items()}


# ---------------------------------------------------------------------------------------------- Brillouin zone
def _fcc_G(a):
    """The 12 shortest reciprocal vectors of the bcc lattice (2 pi / a)(+-1, +-1, 0) and permutations."""
    G = []
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            G += [(s1, s2, 0), (s1, 0, s2), (0, s1, s2)]
    return 2 * math.pi / a * np.array(G, float)


def bz_boundary_distance(n, a=A_YIG):
    """Distance from Gamma to the boundary of the first Brillouin zone of the bcc lattice (a rhombic dodecahedron
    bounded by the planes G/2 of the 12 shortest G) along the unit vectors n (..., 3): min |G|^2 / (2 n.G), n.G > 0."""
    n = np.asarray(n, float)
    G = _fcc_G(a)
    nG = n @ G.T
    with np.errstate(divide="ignore"):
        t = np.where(nG > 1e-12, np.sum(G * G, 1) / (2 * np.where(nG > 1e-12, nG, 1.0)), np.inf)
    return np.min(t, axis=-1)


def bz_faces(a=A_YIG):
    """The 12 rhombic faces of the first zone, each as (c, e1, e2): corners c (an H point), c + e1, c + e2 (P points)
    and c + e1 + e2 (the other H point); H = (2 pi / a)(1, 0, 0) and permutations, P = (pi / a)(1, 1, 1) and signs."""
    H = 2 * math.pi / a * np.vstack([np.eye(3), -np.eye(3)])
    P = math.pi / a * np.array(list(np.ndindex(2, 2, 2)), float) * 2 - math.pi / a
    out = []
    for G in _fcc_G(a):
        h = 0.5 * G @ G
        Hs = [x for x in H if abs(x @ G - h) < 1e-9 * h]
        Ps = [x for x in P if abs(x @ G - h) < 1e-9 * h]
        if len(Hs) != 2 or len(Ps) != 2 or not np.allclose(Ps[0] + Ps[1] - Hs[0], Hs[1]):
            raise RuntimeError("bz_faces: rhombic dodecahedron construction failed")
        out.append((Hs[0], Ps[0] - Hs[0], Ps[1] - Hs[0]))
    return out


def fold_bz(k, a=A_YIG):
    """Fold Cartesian k (..., 3) into the first Brillouin zone (Wigner-Seitz cell of the reciprocal fcc lattice)."""
    k = np.asarray(k, float)
    B = 2 * math.pi * np.linalg.inv(primitive_cell(a)[0]).T
    best = k.copy()
    for m in np.ndindex(5, 5, 5):
        c = k - (np.array(m) - 2) @ B
        sel = np.linalg.norm(c, axis=-1) < np.linalg.norm(best, axis=-1) - 1e-9
        best = np.where(sel[..., None], c, best)
    return best


# ---------------------------------------------------------------------------------------------- the model
@dataclass
class YIGGarnet:
    """
    LSWT model of YIG (module text).  J: exchange dict (meV; PRINCEP_2017 default), B: applied field (T), mu0Ms (T):
    the saturation magnetization of the dipolar gap (dipolar=True: B_eff = sqrt(B (B + mu0 Ms)), else B), a: lattice
    constant (A), S: spin.  Attributes after construction: A (primitive vectors), pos, kind, sigma, bonds (shells),
    quartic (the AntiferromagnetQuartic with these bonds: LSWT modes and the four-magnon vertex), n_plus = 12.
    Band order of every method: 0-11 the alpha bands (S^z = -1) by decreasing energy (11 = acoustic), 12-19 the beta
    bands (S^z = +1, opposite chirality) by increasing energy (12 = the lowest one).
    """
    J: dict = field(default_factory=lambda: dict(PRINCEP_2017))
    B: float = 0.01
    mu0Ms: float = 0.18
    dipolar: bool = True
    a: float = A_YIG
    S: float = S_FE
    name: str = "YIG (Princep et al. 2017)"

    def __post_init__(self):
        from ..engines.magnon_interactions import AntiferromagnetQuartic
        self.A, self.pos, self.kind, self.sigma = primitive_cell(self.a)
        self.bonds = shells(self.a)
        missing = {b["label"] for b in self.bonds} - set(self.J)
        if missing:
            raise ValueError(f"exchange constants missing for {sorted(missing)}")
        bl = [(b["i"], b["j"], b["R"], float(self.J[b["label"]]), 0.0) for b in self.bonds
              if self.J[b["label"]] != 0.0]
        self.quartic = AntiferromagnetQuartic(self.A, self.sigma, self.S, bl, K=0.0, B=self.Bz, positions=self.pos,
                                              name=self.name)
        self.n = len(self.sigma)
        self.n_plus = int(np.sum(self.sigma > 0))
        self.acoustic = self.n_plus - 1
        self.beta_low = self.n_plus
        self.recip = 2 * math.pi * np.linalg.inv(self.A).T
        self.cell_volume = abs(float(np.linalg.det(self.A)))            # A^3 (= a^3 / 2)
        self._real = all(np.allclose(M.imag, 0.0) for M in self.quartic.hop0.values())

    # -------------------------------------------------------------- field
    @property
    def B_eff(self):
        """Field (T) of the Zeeman term: sqrt(B (B + mu0 Ms)) with the dipolar gap, else B."""
        return math.sqrt(self.B * (self.B + self.mu0Ms)) if self.dipolar else self.B

    @property
    def Bz(self):
        """hbar gamma_e B_eff (meV): the energy of the uniform acoustic mode."""
        return HBAR_GAMMA_MEV * self.B_eff

    # -------------------------------------------------------------- bands
    def modes(self, k):
        """Energies E (..., 20) (meV) and eigenvector columns t (..., 20, 20), t^dag eta t = +1 (alpha), -1 (beta)
        in the model's band order (class text); beta columns are those of eta h(-k) (engines.magnon_interactions)."""
        k = np.asarray(k, float)
        if not self._real:
            return self.quartic.modes(k)
        # real hoppings: h(-k) = h(k)^*, so the beta columns at -k are the complex conjugates of the hole columns at
        # k (one diagonalization instead of two; same energies and order as AntiferromagnetQuartic.modes)
        L, t = self.quartic._diag(self.quartic.bloch(k))
        npl = self.n_plus
        return (np.concatenate([L[..., :npl], -L[..., npl:]], -1),
                np.concatenate([t[..., :npl], np.conj(t[..., npl:])], -1))

    def energies(self, k):
        return self.modes(k)[0]

    def _dh(self, k):
        """d h / d k (..., 3, 20, 20) of the reduced Bloch matrix (periodic gauge: cell phases)."""
        k = np.asarray(k, float)
        out = np.zeros(k.shape[:-1] + (3, self.n, self.n), complex)
        for R, M in self.quartic.hop0.items():
            r = self.quartic._rvec(R)
            ph = np.exp(1j * (k @ r))
            out = out + (1j * ph[..., None, None, None] * r[:, None, None]) * M
        return out

    def bands(self, k):
        """(E, v, t): energies (..., 20) meV, group velocities (..., 20, 3) in meV A (hbar v), eigenvectors.
        Hellmann-Feynman for the para-unitary problem: dL/dk = t^dag (dh/dk) t / (t^dag eta t); alpha bands at k,
        beta bands E(k) = -L(-k), so hbar v = dL/dq at q = -k = t^dag dh(-k) t / (t^dag eta t)."""
        k = np.asarray(k, float)
        E, t = self.modes(k)
        dp, dm = self._dh(k), self._dh(-k)
        npl = self.n_plus
        eta = self.sigma.astype(float)
        norm = np.einsum("...ib,i,...ib->...b", np.conj(t), eta, t).real
        va = np.einsum("...ib,...xij,...jb->...bx", np.conj(t[..., :npl]), dp, t[..., :npl]).real
        vb = np.einsum("...ib,...xij,...jb->...bx", np.conj(t[..., npl:]), dm, t[..., npl:]).real
        v = np.concatenate([va, vb], -2) / norm[..., None]
        return E, v, t

    def spin_per_band(self, k):
        """S^z carried by one magnon of every band at k (..., 20), -t^dag eta t from the eigenvectors (-1 alpha,
        +1 beta)."""
        _, t = self.modes(k)
        return -np.einsum("...ib,i,...ib->...b", np.conj(t), self.sigma.astype(float), t).real

    def sublattice_weights(self, k):
        """(w_d, w_a): sum over the d and a sites of |t_i|^2 per band (..., 20); w_d - w_a = t^dag eta t, and
        w_d + w_a - 1 measures the Bogoliubov (two-sublattice) mixing."""
        _, t = self.modes(k)
        p = np.abs(t) ** 2
        d = self.sigma > 0
        return p[..., d, :].sum(-2), p[..., ~d, :].sum(-2)

    # -------------------------------------------------------------- long-wavelength constants
    def stiffness(self, h=0.01, direction=(0.0, 0.0, 1.0)):
        """Spin-wave stiffness D (meV A^2) of the acoustic branch, [E(h n) - E(0)] / h^2 with a Richardson step
        (E(k) = Bz + D k^2 + O(k^4))."""
        n = np.asarray(direction, float) / np.linalg.norm(direction)
        E0 = self.energies(np.zeros(3))[self.acoustic]
        e1 = self.energies(h * n)[self.acoustic] - E0
        e2 = self.energies(2 * h * n)[self.acoustic] - E0
        return float((16 * e1 - e2) / (12 * h * h))

    def stiffness_SI(self, **kw):
        """D in J m^2."""
        return self.stiffness(**kw) * MEV * 1e-20

    def gamma_energies(self):
        """Mode energies at Gamma (meV), sorted, with their S^z: (E, s)."""
        k = np.zeros(3)
        E, s = self.energies(k), self.spin_per_band(k)
        o = np.argsort(E)
        return E[o], s[o]

    def parabolic_range(self, direction=(0.0, 0.0, 1.0), tol=0.05, n=400):
        """Largest |k| / |k_H| along `direction` up to which the acoustic branch stays within tol of Bz + D k^2
        (the 'parabolicity' measure of Princep et al., 5 % along (0, 0, 1)); k_H = 2 pi / a."""
        nvec = np.asarray(direction, float) / np.linalg.norm(direction)
        kH = 2 * math.pi / self.a
        D = self.stiffness(direction=nvec)
        x = np.linspace(1e-3, 1.0, n)
        E = self.energies(x[:, None] * kH * nvec[None])[:, self.acoustic] - self.Bz
        par = D * (x * kH) ** 2
        bad = np.abs(par - E) > tol * E
        return float(x[np.argmax(bad)] if np.any(bad) else 1.0)

    # -------------------------------------------------------------- thermodynamics
    def bz_mesh(self, N, shift=0.5):
        """Cartesian k points (N^3, 3) of an N x N x N Monkhorst-Pack mesh of the reciprocal cell (shift in cell
        units avoids Gamma), equal weights 1/N^3."""
        s = (np.arange(N) + shift) / N - 0.5
        f = np.stack(np.meshgrid(s, s, s, indexing="ij"), -1).reshape(-1, 3)
        return f @ self.recip

    def magnetization(self, T, N=16, k=None, w=None, E=None, s=None):
        """LSWT magnetization M(T)/M(0) = 1 - (N_alpha - N_beta) / (net spin per cell): alpha magnons lower S^z by one,
        beta magnons raise it.  Bose occupations on the N^3 mesh, or on the points k (1/A) with weights w (d^3k, the
        zone average is sum w f / V_BZ; equal weights if w is None).  E (meV) and s (S^z per band) of the points may
        be passed to skip the diagonalization.  T in K."""
        kk = self.bz_mesh(N) if k is None else np.asarray(k, float)
        if E is None or s is None:
            E, t = self.modes(kk)
            s = -np.einsum("...ib,i,...ib->...b", np.conj(t), self.sigma.astype(float), t).real
        wn = None if w is None else np.asarray(w, float) * self.cell_volume / (2 * math.pi) ** 3
        out = []
        for TT in np.atleast_1d(T):
            x = E / (K_B * TT / MEV)
            nb = 1.0 / np.expm1(np.clip(x, 1e-12, 700))
            per_k = np.sum(s * nb, -1)
            dS = np.mean(per_k) if wn is None else float(np.sum(wn * per_k))      # S^z gained per cell
            out.append(1.0 + dS / (self.S * np.sum(self.sigma)))
        return np.array(out) if np.ndim(T) else float(out[0])
