"""Small synthetic FLEUR wannierlib folders (a few KB) for the fast tests and the README; NOT first-principles data.

spinor/      a layered Qi-Wu-Zhang model (2 spinor functions, tetragonal cell a = 3 A, c = 4 A):
             H(k) = t [sin(k.a1) sx + sin(k.a2) sy + (m + cos(k.a1) + cos(k.a2)) sz] + tz cos(k.a3) + t2 cos(2 k.a1),
             written in a ROTATED basis W' = W V (V a fixed 2 x 2 unitary) with the two functions at different centres,
             so the position matrix A(R = 0) = V^+ diag(tau) V has off-diagonal elements.  Files: WF1_hr.dat (the
             R = +-2 a1 terms carry degeneracy 2), WF1_r.dat, rspauli.1 (V^+ sigma V), anglmomrs.1.gz, rssocmat.1.gz,
             WF1.win, out.xml (centres, Fermi energy).
collinear/   one s-like function per spin channel on a simple cubic lattice (a = 2.5 A), exchange splitting +-dx,
             WF1_hr.dat / WF2_hr.dat, WF1_r.dat / WF2_r.dat, the combined 2N rspauli.1 and rssocmat.1 (a Rashba-like
             nearest-neighbour coupling i lam (sigma x d)_z, in Hartree) and inp.xml (bravaisMatrix in Bohr).

    python make_fixture.py            # rewrite both folders next to this file
"""
import gzip
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
from qinetic.inputs import fleur as FL                          # noqa: E402
from qinetic.inputs import wannier90 as W90                     # noqa: E402

SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.diag([1.0 + 0j, -1.0])
I2 = np.eye(2, dtype=complex)

# spinor model
CELL_T = np.diag([3.0, 3.0, 4.0])
QWZ = dict(t=1.0, m=-1.0, tz=0.15, t2=0.1)
TAU = np.array([[0.0, 0.0, 0.0], [0.6, 0.3, 0.2]])              # Angstrom, centres of the unrotated functions
THETA = 0.7
V = np.array([[np.cos(THETA), -np.sin(THETA) * np.exp(-0.4j)], [np.sin(THETA) * np.exp(0.4j), np.cos(THETA)]])
L0 = [np.array([[0.2, 0.1j], [-0.1j, -0.3]]), np.array([[0.0, 0.05], [0.05, 0.1]]), np.diag([0.5 + 0j, -0.5])]
SOC0 = 0.002                                                    # Hartree
EF_T = 0.25                                                     # eV (written as Hartree in out.xml)

# collinear model
CELL_C = np.eye(3) * 2.5
COL = dict(eps=0.0, dx=0.6, t=0.4, lam=0.003)                    # eV, eV, eV, Hartree


def qwz_hoppings(t, m, tz, t2):
    """{R: H(R)} of the layered QWZ model, unrotated basis."""
    H = {(0, 0, 0): t * m * SZ}
    H[(1, 0, 0)] = t * (SX / 2j + SZ / 2)
    H[(0, 1, 0)] = t * (SY / 2j + SZ / 2)
    H[(0, 0, 1)] = tz / 2 * I2
    H[(2, 0, 0)] = t2 / 2 * I2
    for R in list(H):
        if R != (0, 0, 0):
            H[tuple(-x for x in R)] = H[R].conj().T
    return H


def spinor_model():
    """(irvec, ndegen, H_R, A_R, ops) of the rotated spinor fixture, values as written (undivided)."""
    H = qwz_hoppings(**QWZ)
    irvec = np.array(sorted(H))
    deg = np.array([2 if abs(R[0]) == 2 else 1 for R in irvec])
    Vd = V.conj().T
    Hr = np.array([Vd @ H[tuple(R)] @ V for R in irvec]) * deg[:, None, None]
    A = np.zeros((len(irvec), 3, 2, 2), complex)
    i0 = int(np.flatnonzero((irvec == 0).all(1))[0])
    for a in range(3):
        A[i0, a] = Vd @ np.diag(TAU[:, a]) @ V
    spin = np.zeros((len(irvec), 3, 2, 2), complex)
    spin[i0] = [Vd @ s @ V for s in (SX, SY, SZ)]
    orb = np.zeros_like(spin)
    orb[i0] = [Vd @ x @ V for x in L0]
    soc = np.zeros((len(irvec), 2, 2, 2, 2), complex)
    soc[i0, 0, 0] = SOC0 * Vd @ SZ @ V                             # one non-zero spin block
    return irvec, deg, Hr, A, {"spin": spin, "orbital": orb, "spin_orbit": soc}


def collinear_model():
    """(irvec, ndegen, H1, H2, A1, A2, spin (2N), soc (2N, 2x2 blocks)) of the collinear fixture."""
    p = COL
    irvec = np.array([[0, 0, 0]] + [s * e for e in np.eye(3, dtype=int) for s in (1, -1)])
    deg = np.ones(len(irvec), int)
    H1 = np.array([[[p["eps"] - p["dx"]]] if (R == 0).all() else [[-p["t"]]] for R in irvec], complex)
    H2 = np.array([[[p["eps"] + p["dx"]]] if (R == 0).all() else [[-p["t"]]] for R in irvec], complex)
    A1 = np.zeros((len(irvec), 3, 1, 1), complex)
    A2 = np.zeros_like(A1)
    A2[0, :, 0, 0] = [0.1, 0.0, 0.0]                               # channel 2 centre slightly off the atom
    spin = np.zeros((len(irvec), 3, 2, 2), complex)
    spin[0] = [SX, SY, SZ]
    soc = np.zeros((len(irvec), 2, 2, 2, 2), complex)
    for i, R in enumerate(irvec):
        if (R == 0).all() or R[2] != 0:
            continue
        # i lam (sigma x d)_z = i lam (sx dy - sy dx): up-down blocks of the 2N matrix
        M = 1j * p["lam"] * (SX * R[1] - SY * R[0])
        soc[i, 0, 1, 0, 1] = M[0, 1]                               # (s, s') = (up, down) block, element (1, 2)
        soc[i, 1, 0, 1, 0] = M[1, 0]
    return irvec, deg, H1, H2, A1, A2, spin, soc


def _write_hr(path, irvec, deg, Hr):
    """Wannier90 hr layout with the values exactly as given (already multiplied by deg)."""
    nw = Hr.shape[-1]
    with open(path, "w") as f:
        f.write(" written by make_fixture.py : H(R) in eV, W90 hr format\n")
        f.write(f"{nw:12d}\n{len(irvec):12d}\n")
        for i in range(0, len(deg), 15):
            f.write("".join(f"{d:5d}" for d in deg[i:i + 15]) + "\n")
        for R, M in zip(irvec, Hr):
            for n in range(nw):
                for m in range(nw):
                    f.write(f"{R[0]:5d}{R[1]:5d}{R[2]:5d}{m + 1:5d}{n + 1:5d}{M[m, n].real:16.10f}{M[m, n].imag:16.10f}\n")


def _gz(path):
    with open(path, "rb") as f, gzip.open(path + ".gz", "wb") as g:
        g.write(f.read())
    os.remove(path)


def write_spinor(folder):
    os.makedirs(folder, exist_ok=True)
    irvec, deg, Hr, A, ops = spinor_model()
    _write_hr(os.path.join(folder, "WF1_hr.dat"), irvec, deg, Hr)
    FL.write_vector(os.path.join(folder, "WF1_r.dat"), irvec, A * deg[:, None, None, None], digits=10)
    FL.write_generic(os.path.join(folder, "rspauli.1"), irvec, ops["spin"], fmt="generic")
    FL.write_generic(os.path.join(folder, "anglmomrs.1.gz"), irvec, ops["orbital"], fmt="generic")
    FL.write_generic(os.path.join(folder, "rssocmat.1.gz"), irvec, ops["spin_orbit"], fmt="spinor2x2")
    W90.write_win_cell(os.path.join(folder, "WF1.win"), CELL_T)
    c = np.real(np.einsum("ann->na", A[int(np.flatnonzero((irvec == 0).all(1))[0])]))
    with open(os.path.join(folder, "out.xml"), "w") as f:
        f.write('<?xml version="1.0"?>\n<fleurOutput>\n <iteration>\n')
        f.write(f'  <FermiEnergy value="{EF_T / FL.HARTREE:.12f}" units="Htr"/>\n  <wannierlibReport>\n')
        for i, x in enumerate(c):
            f.write(f'   <wannierFunction index="{i + 1}" x="{x[0]:.12f}" y="{x[1]:.12f}" z="{x[2]:.12f}" '
                    f'spread="1.0"/>\n')
        f.write("  </wannierlibReport>\n </iteration>\n</fleurOutput>\n")


def write_collinear(folder):
    os.makedirs(folder, exist_ok=True)
    irvec, deg, H1, H2, A1, A2, spin, soc = collinear_model()
    _write_hr(os.path.join(folder, "WF1_hr.dat"), irvec, deg, H1)
    _write_hr(os.path.join(folder, "WF2_hr.dat"), irvec, deg, H2)
    FL.write_vector(os.path.join(folder, "WF1_r.dat"), irvec, A1)
    FL.write_vector(os.path.join(folder, "WF2_r.dat"), irvec, A2)
    FL.write_generic(os.path.join(folder, "rspauli.1"), irvec, spin, fmt="generic")
    FL.write_generic(os.path.join(folder, "rssocmat.1"), irvec, soc, fmt="spinor2x2")
    b = CELL_C / FL.BOHR
    with open(os.path.join(folder, "inp.xml"), "w") as f:
        f.write('<?xml version="1.0"?>\n<fleurInput>\n <cell>\n  <bulkLattice scale="1.0">\n   <bravaisMatrix>\n')
        for i in range(3):
            f.write(f"    <row-{i + 1}>{b[i, 0]:.16f} {b[i, 1]:.16f} {b[i, 2]:.16f}</row-{i + 1}>\n")
        f.write("   </bravaisMatrix>\n  </bulkLattice>\n </cell>\n</fleurInput>\n")


def write_all(folder=HERE):
    write_spinor(os.path.join(folder, "spinor"))
    write_collinear(os.path.join(folder, "collinear"))


if __name__ == "__main__":
    write_all(sys.argv[1] if len(sys.argv) > 1 else HERE)
