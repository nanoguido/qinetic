"""
Magnetic supercells and spin textures: skyrmion crystals and other large-cell non-collinear orders.

  * supercell / supercell_bonds / tile_sites: the L1 x L2 magnetic cell of a chemical lattice and its bonds;
  * skyrmion_guess: a Neel or Bloch skyrmion (one per magnetic cell) to start the classical minimization;
  * skyrmion_number: Q_sk = (1/4 pi) sum of the solid angles of the elementary triangles (Berg and Luscher,
    Nucl. Phys. B 190, 412 (1981)), an integer for a smooth texture;
  * skyrmion_crystal: triangular lattice with ferromagnetic exchange, interfacial DMI D_ij = D (z x e_ij), easy-axis
    anisotropy and a field along z, relaxed in an L x L supercell (the model of A. Roldan-Molina, A. S. Nunez and
    J. Fernandez-Rossier, New J. Phys. 18, 045015 (2016), Eq. (1)), ready for noncollinear.build_model.

Package conventions (noncollinear.py): H = sum_<ij> S_i^T J_ij S_j + sum_i K (S_i.u)^2 - sum_i B.S_i, J > 0
antiferromagnetic, S_i^T [D]_x S_j = D.(S_i x S_j).  Roldan-Molina et al. write -J S.S - K (S^z)^2 - h.S, so
J_pkg = -J, K_pkg = -K, B = h z, and the same D_ij.(S_i x S_j).
"""
import numpy as np

from ..lattice import Lattice, preset
from . import noncollinear as NC


# ------------------------------------------------------------------ supercells
def supercell(lat, L1, L2):
    """Magnetic cell a1' = L1 a1, a2' = L2 a2.  Site (i, m1, m2) of the chemical cell m1 a1 + m2 a2 has index
    (m1 L2 + m2) n + i."""
    sites, names = [], []
    for m1 in range(L1):
        for m2 in range(L2):
            for i in range(lat.n):
                sites.append(lat.sites[i] + m1 * lat.a1 + m2 * lat.a2)
                names.append(f"{lat.names[i]}_{m1}_{m2}")
    return Lattice(L1 * lat.a1, L2 * lat.a2, np.array(sites), names=names)


def supercell_index(lat, L1, L2, i, m1, m2):
    return (m1 * L2 + m2) * lat.n + i


def supercell_bonds(lat, bonds, L1, L2):
    """The ordered bonds of the chemical cell, copied to every chemical cell of the L1 x L2 magnetic cell."""
    out = []
    for b in bonds:
        for m1 in range(L1):
            for m2 in range(L2):
                q1, r1 = divmod(m1 + b.R[0], L1)
                q2, r2 = divmod(m2 + b.R[1], L2)
                out.append(NC.Bond(supercell_index(lat, L1, L2, b.i, m1, m2),
                                   supercell_index(lat, L1, L2, b.j, r1, r2), (q1, q2), b.Jt))
    return out


def tile_sites(x, lat, L1, L2):
    """Per-site array of the chemical cell (n, ...) repeated over the magnetic cell (L1 L2 n, ...)."""
    x = np.asarray(x)
    return np.concatenate([x] * (L1 * L2), axis=0)


# ------------------------------------------------------------------ interactions of the triangular model
def interfacial_bonds(lat, J, D, shell=1):
    """Ordered nearest-neighbour bonds with J 1 + [D (z x e_ij)]_x (interfacial DMI, Neel skyrmions)."""
    out = []
    for (i, j, n1, n2, d) in lat.shell(shell):
        e = np.array([d[0], d[1], 0.0]) / np.linalg.norm(d)
        Dv = D * np.cross([0.0, 0.0, 1.0], e)
        out.append(NC.Bond(i, j, (n1, n2), J * np.eye(3) + NC.dmi_matrix(Dv)))
    return out


# ------------------------------------------------------------------ textures
def _minimum_image(lat, r, c):
    """r - c folded into the Wigner-Seitz-like cell of the lattice (shortest image)."""
    A = np.array([lat.a1, lat.a2]).T
    f = np.linalg.solve(A, (r - c).T).T
    best = None
    for s1 in (-1, 0, 1):
        for s2 in (-1, 0, 1):
            v = ((f - np.round(f)) + np.array([s1, s2])) @ A.T
            best = v if best is None else np.where((np.linalg.norm(v, axis=1) < np.linalg.norm(best, axis=1))[:, None],
                                                    v, best)
    return best


def skyrmion_guess(lat, radius, helicity=0.0, polarity=-1, center=None):
    """One skyrmion per magnetic cell: polar angle theta(rho) = pi (1 - rho/radius) inside, background along
    -polarity z, core along polarity z; in-plane angle phi + helicity (0 or pi: Neel, +-pi/2: Bloch)."""
    c = 0.5 * (lat.a1 + lat.a2) if center is None else np.asarray(center, float)
    v = _minimum_image(lat, lat.sites, c)
    rho = np.linalg.norm(v, axis=1)
    phi = np.arctan2(v[:, 1], v[:, 0]) + helicity
    th = np.where(rho < radius, np.pi * (1 - rho / radius), 0.0)
    mz = -polarity * np.cos(th)
    return np.column_stack([np.sin(th) * np.cos(phi), np.sin(th) * np.sin(phi), mz])


def solid_angle(n1, n2, n3):
    """Signed solid angle of the spherical triangle (n1, n2, n3) (Berg and Luscher; Oosterom and Strackee)."""
    num = np.einsum("...i,...i->...", n1, np.cross(n2, n3))
    den = 1.0 + np.einsum("...i,...i->...", n1, n2) + np.einsum("...i,...i->...", n2, n3) \
        + np.einsum("...i,...i->...", n3, n1)
    return 2.0 * np.arctan2(num, den)


def skyrmion_number(chem, L1, L2, dirs):
    """Q_sk = (1/4 pi) sum over the elementary triangles of the magnetic cell (chemical lattice with one site:
    triangles (r, r + a1, r + a2) and (r + a1, r + a1 + a2, r + a2), counterclockwise for a1 x a2 > 0)."""
    if chem.n != 1:
        raise ValueError("skyrmion_number: a chemical lattice with one site per cell is needed")
    idx = lambda m1, m2: supercell_index(chem, L1, L2, 0, m1 % L1, m2 % L2)
    tot = 0.0
    for m1 in range(L1):
        for m2 in range(L2):
            a, b, c, d = dirs[idx(m1, m2)], dirs[idx(m1 + 1, m2)], dirs[idx(m1, m2 + 1)], dirs[idx(m1 + 1, m2 + 1)]
            tot += solid_angle(a, b, c) + solid_angle(b, d, c)
    sgn = np.sign(chem.a1[0] * chem.a2[1] - chem.a1[1] * chem.a2[0])
    return float(sgn * tot / (4 * np.pi))


def skyrmion_crystal(L, J=1.0, D=1.0, K=0.5, h=0.36, S=1.0, helicities=(0.0, np.pi), radius=None):
    """
    Classical skyrmion crystal of the triangular lattice in the L x L magnetic cell (a1' = L a1, a2' = L a2), in
    the variables of Roldan-Molina, Nunez and Fernandez-Rossier, Eq. (1): H = -J sum S.S + sum D_ij.(S_i x S_j)
    - K sum (S^z)^2 - h sum S^z, D_ij = D (z x e_ij).  Starts from Neel skyrmions with the helicities given and keeps
    the lowest relaxed state.  Returns dict(lattice, chemical, bonds, dirs, K, axes, B, S, E_per_spin, Q_sk, L).
    """
    chem = preset("triangular")
    lat = supercell(chem, L, L)
    bonds = supercell_bonds(chem, interfacial_bonds(chem, -J, D), L, L)
    n = lat.n
    Kp = np.full(n, -float(K)); axes = np.tile([0.0, 0.0, 1.0], (n, 1))
    B = np.tile([0.0, 0.0, float(h)], (n, 1))
    field = lambda d: NC.classical_field(lat, d, bonds, S, Kp, axes, B)
    energy = lambda d: NC.classical_energy(lat, d, bonds, S, Kp, axes, B)
    R0 = 0.45 * L if radius is None else radius
    best = None
    for hel in helicities:
        d0 = skyrmion_guess(lat, R0, helicity=hel, polarity=-int(np.sign(h) or 1))
        try:
            d, E, _ = NC.minimize_spins(field, energy, d0, tol=1e-10)
        except RuntimeError:
            continue
        if best is None or E < best[1]:
            best = (d, E)
    if best is None:
        raise RuntimeError("skyrmion_crystal: no relaxed state")
    d, E = best
    return dict(lattice=lat, chemical=chem, bonds=bonds, dirs=d, K=Kp, axes=axes, B=B, S=S, L=L,
                E_per_spin=E / n, Q_sk=skyrmion_number(chem, L, L, d))


def ferromagnet_energy_per_spin(J=1.0, K=0.5, h=0.36, S=1.0, z=6):
    """Energy per spin of the saturated state along +z (same variables): -z J S^2 / 2 - K S^2 - h S."""
    return -0.5 * z * J * S ** 2 - K * S ** 2 - h * S


def skyrmion_model(sk, quantum_anisotropy=False, name="skyrmion crystal"):
    """noncollinear.build_model for a relaxed skyrmion_crystal (large-S single-ion term by default, as in the
    classical-frame Holstein-Primakoff expansion of Roldan-Molina et al.)."""
    return NC.build_model(sk["lattice"], sk["dirs"], sk["S"], sk["bonds"], K=sk["K"], axes=sk["axes"], B=sk["B"],
                          quantum_anisotropy=quantum_anisotropy, name=name)
