"""Writes the example files of tutorial 45 from known models (no first-principles data):
  graphene_tb_hr.dat, graphene_tb_centres.xyz, graphene_tb.win   the tight-binding model of ../input.toml, in
                                                                 Wannier90's formats (6 decimals, as Wannier90)
  phonopy.yaml, FORCE_CONSTANTS                                  nearest-neighbour springs SPRINGS on a 4 x 4 x 1
                                                                 supercell of a carbon honeycomb sheet (compact
                                                                 force constants: the rows of the two primitive atoms)
  weyl_hr.dat, weyl.win, weyl_centres.xyz                        3D: the two-node Weyl semimetal of tutorial 43
                                                                 (cubic cell, A_CUBIC), 10 decimals
  cscl/phonopy.yaml, cscl/FORCE_CONSTANTS                        3D: CsCl-type crystal, nearest-neighbour springs
                                                                 SPRINGS_3D, masses MASSES_3D, 4 x 4 x 4 supercell
    python make_files.py"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
from qinetic.inputs import config as C                 # noqa: E402
from qinetic.inputs import phonopy as PH               # noqa: E402
from qinetic.inputs import wannier90 as W90            # noqa: E402
from qinetic.models.phonons import spring_block        # noqa: E402

A_CC = 1.42                                             # Angstrom
VACUUM = 15.0                                           # a3 (Angstrom)
SPRINGS = dict(kL=25.0, kT=10.0, kZ=4.0)                # eV / A^2, illustrative (longitudinal, transverse, flexural)
MASS = 12.011                                           # amu
NSUPER = 4
A_CUBIC = 4.0                                           # Angstrom (3D examples)
SPRINGS_3D = dict(kL=4.0, kT=1.0)                       # eV / A^2, illustrative
MASSES_3D = (39.1, 79.9)                                # amu (K, Br-like masses on a CsCl lattice), illustrative


def weyl_table(lam=0.5):
    """H = sin kx sx + sin ky sy + (2 - cos kx - cos ky + cos kz) sz + lam sin kz (tutorial 43), k in units of 1/a."""
    sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1.0, -1.0]) + 0j
    H = {(0, 0, 0): 2 * sz}
    for e, s in (((1, 0, 0), sx), ((0, 1, 0), sy)):
        H[e] = s / 2j - sz / 2
        H[tuple(-x for x in e)] = -s / 2j - sz / 2
    H[(0, 0, 1)] = sz / 2 + lam * np.eye(2) / 2j
    H[(0, 0, -1)] = sz / 2 - lam * np.eye(2) / 2j
    return H


def write_wannier90_3d(folder=HERE):
    seed = os.path.join(folder, "weyl")
    W90.write_hr(seed + "_hr.dat", weyl_table(), digits=10,
                 comment="weyl: two-node Weyl semimetal of qinetic tutorials 43/45 (not a DFT calculation)")
    W90.write_win_cell(seed + ".win", A_CUBIC * np.eye(3))
    W90.write_centres(seed + "_centres.xyz", np.zeros((2, 3)), atoms=[("X", np.zeros(3))])


def write_phonopy_3d(folder=os.path.join(HERE, "cscl"), n=4):
    os.makedirs(folder, exist_ok=True)
    A = A_CUBIC * np.eye(3)
    frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    d = A_CUBIC * np.sqrt(3) / 2
    SL, sfrac, fc = PH.spring_force_constants(A, frac, (n, n, n), [(d, SPRINGS_3D["kL"], SPRINGS_3D["kT"])])
    cells = n ** 3
    rows = [0, cells]
    PH.write_structure(os.path.join(folder, "phonopy.yaml"), A, frac, ["K", "Br"], list(MASSES_3D), np.diag([n] * 3),
                       SL, sfrac, ["K"] * cells + ["Br"] * cells, [MASSES_3D[0]] * cells + [MASSES_3D[1]] * cells)
    PH.write_force_constants(os.path.join(folder, "FORCE_CONSTANTS"), fc[rows], rows)


def write_wannier90(folder=HERE):
    model = C.model_from_config(C.load(os.path.join(HERE, "..", "input.toml")))
    seed = os.path.join(folder, "graphene_tb")
    W90.write_hr(seed + "_hr.dat", {(R[0], R[1], 0): M for R, M in model.hoppings.items()},
                 comment="graphene_tb: tight-binding example of qinetic tutorial 45 (not a DFT calculation)")
    cell = np.zeros((3, 3)); cell[0, :2] = model.lattice.a1; cell[1, :2] = model.lattice.a2; cell[2, 2] = VACUUM
    W90.write_win_cell(seed + ".win", cell)
    W90.write_centres(seed + "_centres.xyz", np.c_[model.positions, np.zeros(model.dim)],
                      atoms=[("C", np.r_[p, 0.0]) for p in model.lattice.sites])
    return model


def write_phonopy(folder=HERE, n=NSUPER, kL=SPRINGS["kL"], kT=SPRINGS["kT"], kZ=SPRINGS["kZ"], mass=MASS):
    S3 = np.sqrt(3)
    A = np.array([[S3 * A_CC, 0, 0], [S3 / 2 * A_CC, 1.5 * A_CC, 0], [0, 0, VACUUM]])
    frac_u = np.array([[0.0, 0.0, 0.0], [1 / 3, 1 / 3, 0.0]])          # C1 at 0, C2 at (a1 + a2) / 3
    S = np.diag([n, n, 1]); SL = S @ A
    sfrac = np.array([(frac_u[j] + [n1, n2, 0]) / [n, n, 1] for j in range(2) for n1 in range(n) for n2 in range(n)])
    rc = sfrac @ SL
    ns = len(sfrac)
    rows = [0, n * n]                                                  # the two primitive atoms
    fc = np.zeros((2, ns, 3, 3))
    for r, s in enumerate(rows):
        for t in range(ns):
            if t == s:
                continue
            for m1 in (-1, 0, 1):
                for m2 in (-1, 0, 1):
                    d = rc[t] + m1 * SL[0] + m2 * SL[1] - rc[s]
                    if abs(np.linalg.norm(d) - A_CC) < 1e-6:
                        fc[r, t] += spring_block(d[:2], kL, kT, kZ)
        fc[r, s] = -fc[r].sum(0)                                       # acoustic sum rule
    PH.write_structure(os.path.join(folder, "phonopy.yaml"), A, frac_u, ["C", "C"], [mass, mass], S, SL, sfrac,
                       ["C"] * ns, [mass] * ns)
    PH.write_force_constants(os.path.join(folder, "FORCE_CONSTANTS"), fc, rows)
    return A, frac_u


if __name__ == "__main__":
    write_wannier90(); write_phonopy(); write_wannier90_3d(); write_phonopy_3d()
    print("wrote", sorted(f for f in os.listdir(HERE) if not f.endswith(".py")))
