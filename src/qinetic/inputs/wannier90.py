"""
Wannier90 tight-binding models (Mostofi et al., Comput. Phys. Commun. 185, 2309 (2014); user guide, files
seedname_hr.dat, seedname_centres.xyz, seedname.win) as fermion models of the package.

seedname_hr.dat (written with write_hr = .true.):
    line 1      comment (date)
    line 2      num_wann
    line 3      nrpts
    next        the degeneracy of every R (Wigner-Seitz weight), 15 per line
    then        nrpts * num_wann^2 lines  R1 R2 R3 m n Re Im,   <m, 0| H |n, R>   (eV; m, n from 1)
    H(k) = sum_R e^{i k.R} H(R) / deg(R),  R = R1 a1 + R2 a2 + R3 a3.
seedname_centres.xyz (write_xyz = .true.): an XYZ file, num_wann lines 'X x y z' (Wannier centres, Angstrom) then the
    atoms.  seedname.win: the block unit_cell_cart (optional first line 'bohr' or 'ang'), rows a1, a2, a3.

The package's convention is the same: the Bloch table {R: H(R)} gives H(k) = sum_R H(R) e^{ik.R} (lattice gauge) and
the orbital positions (the Wannier centres) enter the covariant derivatives (velocities, polarization, shift
currents).  A model with every R3 = 0 and a3 perpendicular to a1, a2 (a monolayer) becomes a 2D QuadraticModel;
any other is returned as a 3D BlochTable (engines.photogalvanic), the object the 3D optical routines use.
"""
import gzip
import os

import numpy as np

BOHR = 0.529177210903                                            # Angstrom (CODATA 2018)


def open_text(path):
    """Open a text file for reading; path.gz (or a gzip-compressed path) is decompressed on the fly."""
    if not os.path.isfile(path) and os.path.isfile(path + ".gz"):
        path = path + ".gz"
    with open(path, "rb") as f:
        gz = f.read(2) == b"\x1f\x8b"
    return gzip.open(path, "rt") if gz else open(path)


def exists(path):
    """path or path.gz exists."""
    return os.path.isfile(path) or os.path.isfile(path + ".gz")


# ------------------------------------------------------------------ readers
def read_hr(path):
    """{(R1, R2, R3): H(R) / deg(R)} (complex num_wann x num_wann) and num_wann."""
    with open_text(path) as f:
        f.readline()
        nw = int(f.readline().split()[0])
        nr = int(f.readline().split()[0])
        deg = []
        while len(deg) < nr:
            deg += [int(x) for x in f.readline().split()]
        data = np.loadtxt(f, ndmin=2)
    if data.shape != (nr * nw * nw, 7):
        raise ValueError(f"{path}: expected {nr * nw * nw} lines of 7 numbers, found {data.shape}")
    H = {}
    for b in range(nr):
        rows = data[b * nw * nw:(b + 1) * nw * nw]
        R = tuple(int(round(x)) for x in rows[0, :3])
        if np.any(rows[:, :3] != rows[0, :3]):
            raise ValueError(f"{path}: block {b} mixes lattice vectors")
        M = np.zeros((nw, nw), complex)
        M[rows[:, 3].astype(int) - 1, rows[:, 4].astype(int) - 1] = rows[:, 5] + 1j * rows[:, 6]
        H[R] = H.get(R, 0) + M / deg[b]
    return H, nw


def read_centres(path, num_wann=None):
    """Wannier centres (num_wann, 3) from seedname_centres.xyz (the lines labelled X)."""
    with open_text(path) as f:
        lines = f.read().splitlines()
    pts = [[float(x) for x in ln.split()[1:4]] for ln in lines[2:] if ln.split() and ln.split()[0] == "X"]
    pts = np.array(pts)
    if num_wann is not None:
        if len(pts) < num_wann:
            raise ValueError(f"{path}: {len(pts)} centres for {num_wann} Wannier functions")
        pts = pts[:num_wann]
    return pts


def read_win_cell(path):
    """Rows a1, a2, a3 (Angstrom) of the unit_cell_cart block of seedname.win."""
    with open_text(path) as f:
        lines = [ln.split("!")[0].split("#")[0].strip() for ln in f]
    low = [ln.lower().replace(" ", "") for ln in lines]
    try:
        i = low.index("begin" + "unit_cell_cart")
    except ValueError:
        raise ValueError(f"{path}: no unit_cell_cart block")
    rows, scale = [], 1.0
    for ln in lines[i + 1:]:
        if ln.lower().replace(" ", "").startswith("end"):
            break
        if not ln:
            continue
        if ln.lower() in ("bohr", "ang"):
            scale = BOHR if ln.lower() == "bohr" else 1.0
            continue
        rows.append([float(x) for x in ln.split()[:3]])
    return np.array(rows) * scale


def read_r(path):
    """seedname_r.dat (write_rmn = .true.): {(R1, R2, R3): A(R)} with A(R)[a, m, n] = <m, 0| r_a |n, R> (Angstrom,
    complex, shape (3, num_wann, num_wann)) as written, i.e. NOT divided by the Wigner-Seitz degeneracies (the file
    has no degeneracy block; divide by those of seedname_hr.dat).  Rows: R1 R2 R3 m n Re x Im x Re y Im y Re z Im z.
    The diagonal of A(R = 0) holds the Wannier centres."""
    with open_text(path) as f:
        f.readline()
        nw = int(f.readline().split()[0])
        nr = int(f.readline().split()[0])
        data = np.loadtxt(f, ndmin=2)
    if data.shape != (nr * nw * nw, 11):
        raise ValueError(f"{path}: expected {nr * nw * nw} lines of 11 numbers, found {data.shape}")
    A = {}
    for b in range(nr):
        rows = data[b * nw * nw:(b + 1) * nw * nw]
        R = tuple(int(round(x)) for x in rows[0, :3])
        M = np.zeros((3, nw, nw), complex)
        m, n = rows[:, 3].astype(int) - 1, rows[:, 4].astype(int) - 1
        for a in range(3):
            M[a, m, n] = rows[:, 5 + 2 * a] + 1j * rows[:, 6 + 2 * a]
        A[R] = A.get(R, 0) + M
    return A


# ------------------------------------------------------------------ to the package
def _files(seedname):
    base = seedname[:-len("_hr.dat")] if seedname.endswith("_hr.dat") else seedname
    return base + "_hr.dat", base + "_centres.xyz", base + ".win"


def load(seedname, cell=None, centres=None, mu=0.0, charge=1.0, name=None, dimension=None):
    """
    The Wannier90 model seedname (or the path of seedname_hr.dat).
    cell    : rows a1, a2, a3 (Angstrom); default: seedname.win
    centres : (num_wann, 3) Wannier centres (Angstrom); default: seedname_centres.xyz, else every orbital at the origin
    mu      : chemical potential (eV), subtracted from the on-site energies as in the quadratic models
    dimension : 2 (QuadraticModel; needs every R3 = 0 and a3 perpendicular to the plane), 3 (BlochTable),
                default: 2 when possible
    """
    hr, cfile, wfile = _files(seedname)
    H, nw = read_hr(hr)
    if cell is None:
        if not exists(wfile):
            raise ValueError(f"no cell: give cell= or provide {wfile}")
        cell = read_win_cell(wfile)
    cell = np.asarray(cell, float)
    if centres is None:
        centres = read_centres(cfile, nw) if exists(cfile) else np.zeros((nw, 3))
    centres = np.asarray(centres, float).reshape(nw, 3)
    name = name or os.path.basename(hr)
    flat = all(R[2] == 0 for R in H) and abs(cell[0, 2]) < 1e-9 and abs(cell[1, 2]) < 1e-9 \
        and np.linalg.norm(cell[2, :2]) < 1e-9
    dimension = dimension or (2 if flat else 3)
    if dimension == 2:
        if not flat:
            raise ValueError("a 2D model needs every R3 = 0 and a3 along z, a1 and a2 in the plane")
        return to_quadratic_model({(R[0], R[1]): M for R, M in H.items()}, cell[:2, :2], centres[:, :2], mu=mu,
                                  charge=charge, name=name, z=centres[:, 2])
    from ..engines.photogalvanic import BlochTable
    Hm = {R: (M - mu * np.eye(nw) if R == (0, 0, 0) else M) for R, M in H.items()}
    return BlochTable(Hm, cell, centres, charge=charge, name=name)


def to_quadratic_model(H, lattice2, positions2, mu=0.0, charge=1.0, name="wannier90", z=None):
    """A number-conserving fermion QuadraticModel from {(n1, n2): H(R)} (every R, H(-R) = H(R)^dag), a 2D cell and
    the orbital positions."""
    from ..models.lattice import Lattice
    from ..models.model import QuadraticModel, Species
    n = next(iter(H.values())).shape[0]
    hop = {R: np.asarray(M, complex).copy() for R, M in H.items()}
    if (0, 0) not in hop:
        hop[(0, 0)] = np.zeros((n, n), complex)
    hop[(0, 0)] = hop[(0, 0)] - mu * np.eye(n)
    for R, M in hop.items():
        Mm = hop.get((-R[0], -R[1]))
        if Mm is None or np.max(np.abs(Mm - M.conj().T)) > 1e-8 * max(1.0, np.max(np.abs(M))):
            raise ValueError(f"H(-R) != H(R)^dag for R = {R}")
    lat = Lattice(np.asarray(lattice2[0], float), np.asarray(lattice2[1], float), np.asarray(positions2, float),
                  names=[f"w{i + 1}" for i in range(n)], z=None if z is None else np.asarray(z, float))
    species = Species("fermi", np.eye(n), {"charge": charge * np.eye(n)}, nambu=1.0, mu=float(mu))
    return QuadraticModel(lattice=lat, hoppings=hop, positions=np.asarray(positions2, float).copy(), species=species,
                          name=name, bdg=False, extra=dict(wannier90=True))


# ------------------------------------------------------------------ writers (examples, tests)
def write_hr(path, H, degeneracies=None, comment="written by qinetic", digits=6):
    """Write {(R1, R2, R3): H(R)} as seedname_hr.dat; degeneracies {R: int} (default 1), the values are multiplied
    by them so that reading divides them out.  digits = 6 is Wannier90's own format (F12.6)."""
    wd = digits + 6
    Rs = sorted(H)
    nw = np.asarray(H[Rs[0]]).shape[0]
    deg = [int((degeneracies or {}).get(R, 1)) for R in Rs]
    with open(path, "w") as f:
        f.write(comment + "\n")
        f.write(f"{nw:12d}\n{len(Rs):12d}\n")
        for i in range(0, len(deg), 15):
            f.write("".join(f"{d:5d}" for d in deg[i:i + 15]) + "\n")
        for R, d in zip(Rs, deg):
            M = np.asarray(H[R], complex) * d
            for n in range(nw):                                  # Wannier90 order: m fastest
                for m in range(nw):
                    f.write(f"{R[0]:5d}{R[1]:5d}{R[2]:5d}{m + 1:5d}{n + 1:5d}{M[m, n].real:{wd}.{digits}f}{M[m, n].imag:{wd}.{digits}f}\n")


def write_centres(path, centres, atoms=(), comment="Wannier centres, written by qinetic"):
    centres = np.asarray(centres, float)
    with open(path, "w") as f:
        f.write(f"{len(centres) + len(atoms):6d}\n{comment}\n")
        for c in centres:
            f.write(f"X {c[0]:16.8f}{c[1]:16.8f}{c[2]:16.8f}\n")
        for sym, c in atoms:
            f.write(f"{sym:2s}{c[0]:16.8f}{c[1]:16.8f}{c[2]:16.8f}\n")


def write_win_cell(path, cell, units="ang"):
    cell = np.asarray(cell, float)
    with open(path, "w") as f:
        f.write("! cell of the tight-binding example\nbegin unit_cell_cart\n" + units + "\n")
        for a in cell:
            f.write(f"{a[0]:16.10f}{a[1]:16.10f}{a[2]:16.10f}\n")
        f.write("end unit_cell_cart\n")
