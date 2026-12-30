"""
FLEUR wannierlib -> Qinetic: Wannier-interpolated models with the full position matrix and real-space operators.

FLEUR (MaX 9.0, wannierlib) writes, with <operators> ... rs="T" in inp.xml, the real-space matrices O_mn(R) of
several operators between Wannier functions |m,0> and |n,R>.  The files and the layouts read here:

    WF<s>_hr.dat     H(R), eV          Wannier90 hr layout: comment, num_wann, nrpts, degeneracies (15 per line),
                                       then rows  R1 R2 R3 m n Re Im  (m fastest)
    WF<s>_r.dat      A(R) = <m0|r|nR>  Wannier90 r layout, Angstrom: comment, num_wann, nrpts (no degeneracy block),
                                       then rows  R1 R2 R3 m n  Re Im (x)  Re Im (y)  Re Im (z)
    WF<s>_bmn.dat    <m0|H (r - R)|nR> same layout as _r.dat, eV*Angstrom
    rspauli.1        spin (Pauli matrices sigma, no 1/2), rows  R1 R2 R3 m n c Re Im, c = x, y, z fastest, then m,
                     then n (the 'generic' layout of wannierlib's wgauge_io and ju_WIP's reader)
    anglmomrs.1      orbital angular momentum L (units of hbar), same layout as rspauli.1
    rstorque.1       exchange torque, same layout (three components)
    rssocmat.1       spin-orbit coupling, Hartree, rows  R1 R2 R3 m n s s' Re Im  (the 'spinor2x2' layout: s fastest,
                     then s', then n, then m); the four (s, s') spin blocks of <m0|H_SOC|nR>, whose sum is the
                     matrix element (only one of the four is non-zero for a collinear 2N basis)
    WF<s>_centres.xyz, out.xml (<wannierlibReport><wannierFunction index x y z spread>)   centres in Angstrom
    wig_vectors      rows  index R1 R2 R3 degeneracy

Every file may be gzip-compressed (name.gz).  The values are the plain lattice Fourier sums over the coarse mesh,
as Wannier90 writes them: the consumer divides by the Wigner-Seitz degeneracy of each R (Mostofi et al., Comput.
Phys. Commun. 185, 2309 (2014)), here once at load time.  Then, for a k point in reduced coordinates (k = sum_i k_i b_i),

    O(k) = sum_R e^{2 pi i k.R} O(R) / deg(R)                      (Wannier gauge, phase of the cell only)

which is Wannier90's convention (Wang, Yates, Souza and Vanderbilt, PRB 74, 195118 (2006), Eqs. (37)-(40)).  The
Wannier centres enter only through A(R): its R = 0 diagonal.

Spin channels.  A collinear run (jspins = 2, no SOC) writes WF1_* and WF2_* for the two spin channels; they are read
as one 2N model, block-diagonal, with 1..N = channel 1 and N+1..2N = channel 2, the basis of FLEUR's combined 2N
operators rspauli.1, anglmomrs.1 and rssocmat.1 (wannierlib's wgauge_spin_collinear).  H + H_SOC is then
`model.with_soc()`.  A spinor run (l_soc or l_noco) writes a single WF1 set with the doubled number of functions.
"""
import os
import xml.etree.ElementTree as ET

import numpy as np

from . import wannier90 as W90

HARTREE = 27.211386245988                                        # eV (CODATA 2018)
BOHR = W90.BOHR                                                  # Angstrom
OPERATOR_FILES = {"spin": "rspauli.1", "orbital": "anglmomrs.1", "torque": "rstorque.1",
                  "spin_orbit": "rssocmat.1"}


# ------------------------------------------------------------------ low-level readers
def _numbers(f):
    """Every remaining whitespace-separated number of an open text file, as a float array (C parser)."""
    txt = f.read()
    if len(txt) < 2048:
        return np.array(txt.split(), float)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return np.fromstring(txt, sep=" ")


def _blocks(irvec_rows, nw):
    """Unique R of rows (in order of first appearance) and the row -> R index."""
    R, inv = np.unique(irvec_rows, axis=0, return_inverse=True)
    first = np.full(len(R), len(irvec_rows))
    np.minimum.at(first, inv.ravel(), np.arange(len(irvec_rows)))
    order = np.argsort(first)
    rank = np.empty_like(order); rank[order] = np.arange(len(order))
    return R[order], rank[inv.ravel()]


def read_hr(path):
    """(irvec (nR, 3) int, ndegen (nR,) int, H (nR, nw, nw) complex eV), H as written (not divided by ndegen)."""
    with W90.open_text(path) as f:
        f.readline()
        nw = int(f.readline().split()[0])
        nr = int(f.readline().split()[0])
        deg = []
        while len(deg) < nr:
            deg += [int(x) for x in f.readline().split()]
        data = _numbers(f)
    if data.size != nr * nw * nw * 7:
        raise ValueError(f"{path}: expected {nr * nw * nw} rows of 7 numbers, found {data.size} numbers")
    data = data.reshape(-1, 7)
    irvec, ir = _blocks(data[:, :3].round().astype(int), nw)
    if len(irvec) != nr:
        raise ValueError(f"{path}: {len(irvec)} distinct R for nrpts = {nr}")
    H = np.zeros((nr, nw, nw), complex)
    H[ir, data[:, 3].astype(int) - 1, data[:, 4].astype(int) - 1] = data[:, 5] + 1j * data[:, 6]
    return irvec, np.asarray(deg, int), H


def read_vector(path):
    """seedname_r.dat / _bmn.dat layout: (irvec (nR, 3), O (nR, 3, nw, nw) complex) as written."""
    with W90.open_text(path) as f:
        f.readline()
        nw = int(f.readline().split()[0])
        nr = int(f.readline().split()[0])
        data = _numbers(f)
    if data.size != nr * nw * nw * 11:
        raise ValueError(f"{path}: expected {nr * nw * nw} rows of 11 numbers, found {data.size} numbers")
    data = data.reshape(-1, 11)
    irvec, ir = _blocks(data[:, :3].round().astype(int), nw)
    O = np.zeros((len(irvec), 3, nw, nw), complex)
    m, n = data[:, 3].astype(int) - 1, data[:, 4].astype(int) - 1
    for a in range(3):
        O[ir, a, m, n] = data[:, 5 + 2 * a] + 1j * data[:, 6 + 2 * a]
    return irvec, O


def read_generic(path, ncomp=None):
    """rspauli.1 / anglmomrs.1 / rstorque.1 ('generic' layout R1 R2 R3 m n c Re Im):
    (irvec (nR, 3), O (nR, ncomp, nw, nw) complex) as written."""
    with W90.open_text(path) as f:
        data = _numbers(f)
    data = data.reshape(-1, 8)
    irvec, ir = _blocks(data[:, :3].round().astype(int), 0)
    m, n, c = (data[:, 3:6].astype(int) - 1).T
    nw = int(max(m.max(), n.max())) + 1
    ncomp = ncomp or int(c.max()) + 1
    if len(data) != len(irvec) * nw * nw * ncomp:
        raise ValueError(f"{path}: {len(data)} rows for {len(irvec)} R, {nw} functions and {ncomp} components")
    O = np.zeros((len(irvec), ncomp, nw, nw), complex)
    O[ir, c, m, n] = data[:, 6] + 1j * data[:, 7]
    return irvec, O


def read_spinor2x2(path):
    """rssocmat.1 ('spinor2x2' layout R1 R2 R3 m n s s' Re Im): (irvec, O (nR, 2, 2, nw, nw) complex) as written,
    O[R, s, s'] the (s, s') spin block of <m0|H_SOC|nR> (Hartree)."""
    with W90.open_text(path) as f:
        data = _numbers(f)
    data = data.reshape(-1, 9)
    irvec, ir = _blocks(data[:, :3].round().astype(int), 0)
    m, n, s, t = (data[:, 3:7].astype(int) - 1).T
    nw = int(max(m.max(), n.max())) + 1
    if len(data) != len(irvec) * nw * nw * 4:
        raise ValueError(f"{path}: {len(data)} rows for {len(irvec)} R and {nw} functions (x 4 spin blocks)")
    O = np.zeros((len(irvec), 2, 2, nw, nw), complex)
    O[ir, s, t, m, n] = data[:, 7] + 1j * data[:, 8]
    return irvec, O


def read_wig_vectors(path):
    """wig_vectors: (irvec (nR, 3), ndegen (nR,))."""
    with W90.open_text(path) as f:
        d = _numbers(f).reshape(-1, 5).round().astype(int)
    return d[:, 1:4], d[:, 4]


def read_out_xml(path):
    """From FLEUR's out.xml: {'centres' (nw, 3) Angstrom, 'spreads' (nw,) Angstrom^2, 'fermi_energy' eV} (the last
    values written; missing entries are absent)."""
    out = {}
    with W90.open_text(path) as f:
        root = ET.parse(f).getroot()
    rep = root.findall(".//wannierlibReport")
    if rep:
        wf = sorted(rep[-1].findall("wannierFunction"), key=lambda e: int(e.get("index")))
        out["centres"] = np.array([[float(e.get(x)) for x in "xyz"] for e in wf])
        out["spreads"] = np.array([float(e.get("spread")) for e in wf])
    ef = root.findall(".//FermiEnergy")
    if ef:
        u = ef[-1].get("units", "Htr").lower()
        out["fermi_energy"] = float(ef[-1].get("value")) * (HARTREE if u.startswith("h") else 1.0)
    return out


def read_inp_cell(path):
    """Rows a1, a2, a3 (Angstrom) of <bulkLattice scale=..><bravaisMatrix> in FLEUR's inp.xml (Bohr)."""
    with W90.open_text(path) as f:
        txt = f.read()
    root = ET.fromstring(txt.replace("xi:include", "include"))
    lat = root.find(".//bulkLattice")
    if lat is None:
        raise ValueError(f"{path}: no bulkLattice")
    scale = float(lat.get("scale", "1.0"))
    rows = [lat.find(f".//row-{i}").text for i in (1, 2, 3)]
    return np.array([[float(x) for x in r.split()] for r in rows]) * scale * BOHR


def _reindex(irvec_ref, irvec, O):
    """O given on irvec, placed on the order of irvec_ref (zeros where an R is absent)."""
    pos = {tuple(R): i for i, R in enumerate(irvec_ref)}
    out = np.zeros((len(irvec_ref),) + O.shape[1:], O.dtype)
    for j, R in enumerate(irvec):
        i = pos.get(tuple(R))
        if i is None:
            if np.max(np.abs(O[j])) > 1e-12:
                raise ValueError(f"R = {tuple(R)} of an operator file is not in the Hamiltonian's R list")
            continue
        out[i] = O[j]
    return out


# ------------------------------------------------------------------ the model
class WannierModel:
    """A Wannier-interpolated model in Wannier90's gauge: H(R), the full position matrix A(R) and real-space
    operators O(R), all already divided by the Wigner-Seitz degeneracies.

    irvec (nR, 3) int, cell (3, 3) rows a_i (Angstrom), H_R (nR, nw, nw) eV, A_R (nR, 3, nw, nw) Angstrom or None,
    operators {name: (nR, ncomp, nw, nw)} (spin: Pauli sigma; orbital: L/hbar; spin_orbit: eV, summed over the
    four spin blocks).  k points are reduced coordinates (k = sum k_i b_i) unless stated otherwise.
    """

    def __init__(self, irvec, cell, H_R, A_R=None, operators=None, ndegen=None, name="wannier", meta=None):
        self.irvec = np.asarray(irvec, int)
        self.cell = np.asarray(cell, float)
        self.H_R = np.asarray(H_R, complex)
        self.A_R = None if A_R is None else np.asarray(A_R, complex)
        self.operators = dict(operators or {})
        self.ndegen = np.ones(len(self.irvec), int) if ndegen is None else np.asarray(ndegen, int)
        self.name, self.meta = name, dict(meta or {})
        self.nw = self.H_R.shape[-1]
        self.Rcart = self.irvec @ self.cell                       # (nR, 3) Angstrom
        self.recip = 2 * np.pi * np.linalg.inv(self.cell).T       # rows b_i (1/Angstrom)
        self.volume = abs(np.linalg.det(self.cell))
        self._minus = None

    # ---------------------------------------------------------------- Fourier sums
    def phases(self, k):
        k = np.atleast_2d(np.asarray(k, float))
        return np.exp(2j * np.pi * k @ self.irvec.T)              # (nk, nR)

    def _ft(self, k, O):
        ph = self.phases(k)
        return np.tensordot(ph, O, axes=(1, 0))

    def hamiltonian(self, k):
        """H(k) (nk, nw, nw), eV."""
        return self._ft(k, self.H_R)

    def bands(self, k):
        return np.linalg.eigvalsh(self.hamiltonian(k))

    def position(self, k):
        """Berry connection of the Wannier basis, A(k)[a] = sum_R e^{ik.R} <m0|r_a|nR> (nk, 3, nw, nw), Angstrom."""
        if self.A_R is None:
            raise ValueError("no position matrix (WF*_r.dat) was read")
        return self._ft(k, self.A_R)

    def operator(self, name, k):
        """O(k) (nk, ncomp, nw, nw) in the Wannier gauge."""
        return self._ft(k, self.operators[name])

    def centres(self):
        """Wannier centres <n0|r|n0> (nw, 3), Angstrom: the R = 0 diagonal of the position matrix."""
        i0 = self.index((0, 0, 0))
        return np.real(np.einsum("ann->na", self.A_R[i0])) if self.A_R is not None else \
            np.asarray(self.meta.get("centres", np.zeros((self.nw, 3))))

    # ---------------------------------------------------------------- real-space checks
    def index(self, R):
        hit = np.flatnonzero((self.irvec == np.asarray(R)).all(1))
        if len(hit) != 1:
            raise KeyError(f"R = {R} not in the list")
        return int(hit[0])

    def minus(self):
        """Index of -R for every R (the Wigner-Seitz list is inversion symmetric)."""
        if self._minus is None:
            pos = {tuple(R): i for i, R in enumerate(self.irvec)}
            self._minus = np.array([pos[tuple(-R)] for R in self.irvec])
        return self._minus

    def hermiticity(self, which="H"):
        """max_R |O(R) - O(-R)^dagger| (zero for a Hermitian O(k) at every k) and max |O(R)|."""
        O = {"H": self.H_R[:, None], "A": self.A_R}.get(which)
        if O is None:
            O = self.operators[which]
        O = O.reshape((len(self.irvec), -1) + O.shape[-2:])
        dev = np.abs(O - np.conj(np.swapaxes(O[self.minus()], -1, -2))).max()
        return float(dev), float(np.abs(O).max())

    def hermitized(self, which="A"):
        """A copy with O(R) <- (O(R) + O(-R)^dagger)/2 for the position matrix (which='A') or an operator; this is
        what Wannier90's postw90 does to its own A(R) (get_oper.F90)."""
        new = self.copy()
        if which == "A":
            new.A_R = 0.5 * (self.A_R + np.conj(np.swapaxes(self.A_R[self.minus()], -1, -2)))
        else:
            O = self.operators[which]
            new.operators[which] = 0.5 * (O + np.conj(np.swapaxes(O[self.minus()], -1, -2)))
        return new

    def copy(self):
        return WannierModel(self.irvec, self.cell, self.H_R.copy(), None if self.A_R is None else self.A_R.copy(),
                            {k: v.copy() for k, v in self.operators.items()}, self.ndegen, self.name, self.meta)

    # ---------------------------------------------------------------- variants
    def with_position(self, mode):
        """mode 'full' (as read), 'centres' (A(R) = diag(centres) at R = 0 only: the tight-binding approximation of
        the position operator) or 'none' (A = 0: every function at the cell origin)."""
        new = self.copy()
        if mode == "full":
            return new
        A = np.zeros((len(self.irvec), 3, self.nw, self.nw), complex)
        if mode == "centres":
            c = self.centres()
            i0 = self.index((0, 0, 0))
            for a in range(3):
                A[i0, a] = np.diag(c[:, a])
        elif mode != "none":
            raise ValueError("position mode: 'full', 'centres' or 'none'")
        new.A_R = A
        return new

    def with_soc(self, name="spin_orbit"):
        """H + H_SOC (the spin_orbit operator, eV) as a new model (collinear 2N basis)."""
        new = self.copy()
        new.H_R = self.H_R + self.operators[name][:, 0]
        new.name = self.name + " + SOC"
        return new

    def to_bloch_table(self, mu=0.0, charge=1.0):
        """The package's 3D BlochTable (engines.photogalvanic) in the tight-binding convention: H(R) and the centres
        as orbital positions (the off-diagonal position matrix is dropped)."""
        from ..engines.photogalvanic import BlochTable
        i0 = self.index((0, 0, 0))
        H = {tuple(int(x) for x in R): (M - mu * np.eye(self.nw) if i == i0 else M)
             for i, (R, M) in enumerate(zip(self.irvec, self.H_R))}
        return BlochTable(H, self.cell, self.centres(), charge=charge, name=self.name)


# ------------------------------------------------------------------ loading a FLEUR folder
def _cell(folder, prefix):
    for name, reader in ((prefix + ".win", W90.read_win_cell), ("inp.xml", read_inp_cell)):
        p = os.path.join(folder, name)
        if W90.exists(p):
            try:
                return reader(p)
            except (ValueError, AttributeError, ET.ParseError):
                pass
    p = os.path.join(folder, "lattice.dat")                     # wannierlib's lattice.dat: rows a_i, Angstrom
    if W90.exists(p):
        with W90.open_text(p) as f:
            return _numbers(f).reshape(3, 3)
    raise ValueError(f"{folder}: no cell (give cell=, or provide {prefix}.win, inp.xml or lattice.dat)")


def _channel(folder, prefix, position):
    irvec, deg, H = read_hr(os.path.join(folder, prefix + "_hr.dat"))
    A = None
    rpath = os.path.join(folder, prefix + "_r.dat")
    if position and W90.exists(rpath):
        ir, A = read_vector(rpath)
        A = _reindex(irvec, ir, A)
    return irvec, deg, H, A


def _merge_channels(c1, c2):
    """Two collinear channels -> one 2N block-diagonal set on the union of their R lists."""
    (ir1, d1, H1, A1), (ir2, d2, H2, A2) = c1, c2
    pos = {tuple(R): i for i, R in enumerate(ir1)}
    extra = [R for R in ir2 if tuple(R) not in pos]
    irvec = np.vstack([ir1] + ([np.array(extra)] if extra else []))
    dmap = {tuple(R): d for R, d in zip(ir1, d1)}
    dmap.update({tuple(R): d for R, d in zip(ir2, d2) if tuple(R) not in dmap})
    for R, d in zip(ir2, d2):
        if dmap[tuple(R)] != d:
            raise ValueError(f"R = {tuple(R)}: different degeneracies in the two channels")
    deg = np.array([dmap[tuple(R)] for R in irvec])
    n1, n2 = H1.shape[-1], H2.shape[-1]
    H = np.zeros((len(irvec), n1 + n2, n1 + n2), complex)
    H[:, :n1, :n1] = _reindex(irvec, ir1, H1)
    H[:, n1:, n1:] = _reindex(irvec, ir2, H2)
    A = None
    if A1 is not None and A2 is not None:
        A = np.zeros((len(irvec), 3, n1 + n2, n1 + n2), complex)
        A[:, :, :n1, :n1] = _reindex(irvec, ir1, A1)
        A[:, :, n1:, n1:] = _reindex(irvec, ir2, A2)
    return irvec, deg, H, A


def load(folder, prefix="WF1", cell=None, position=True, operators=("spin", "orbital", "spin_orbit", "torque"),
         channels="auto", name=None):
    """
    The FLEUR wannierlib output in `folder` as a WannierModel.
    prefix    : 'WF1' (spinor or first channel)
    cell      : rows a1, a2, a3 (Angstrom); default: <prefix>.win, else inp.xml, else lattice.dat
    position  : read <prefix>_r.dat (the full position matrix) when present
    operators : which of spin (rspauli.1), orbital (anglmomrs.1), spin_orbit (rssocmat.1, Hartree -> eV) and torque
                (rstorque.1) to read when present
    channels  : 'auto' (WF1 + WF2 as one collinear 2N model when WF2_hr.dat exists), 1 or 2
    """
    folder = os.path.expanduser(folder)
    two = W90.exists(os.path.join(folder, "WF2_hr.dat")) and prefix == "WF1"
    if channels == "auto":
        channels = 2 if two else 1
    if channels == 2:
        irvec, deg, H, A = _merge_channels(_channel(folder, "WF1", position), _channel(folder, "WF2", position))
    else:
        irvec, deg, H, A = _channel(folder, prefix, position)
    if cell is None:
        cell = _cell(folder, prefix)
    w = 1.0 / deg
    ops = {}
    for op in operators or ():
        p = os.path.join(folder, OPERATOR_FILES[op])
        if not W90.exists(p):
            continue
        if op == "spin_orbit":
            ir, O = read_spinor2x2(p)
            O = O.sum(axis=(1, 2))[:, None] * HARTREE
        else:
            ir, O = read_generic(p, 3)
        if O.shape[-1] != H.shape[-1]:
            raise ValueError(f"{p}: {O.shape[-1]} functions, the Hamiltonian has {H.shape[-1]}")
        ops[op] = _reindex(irvec, ir, O) * w[:, None, None, None]
    meta = {"folder": folder, "channels": channels, "ndegen_sum": float(w.sum())}
    xml = os.path.join(folder, "out.xml")
    if W90.exists(xml):
        try:
            meta.update(read_out_xml(xml))
        except ET.ParseError:
            pass
    if "centres" not in meta:
        cx = os.path.join(folder, prefix + "_centres.xyz")
        if W90.exists(cx):
            meta["centres"] = W90.read_centres(cx, H.shape[-1])
    return WannierModel(irvec, cell, H * w[:, None, None], None if A is None else A * w[:, None, None, None],
                        ops, deg, name or f"FLEUR {os.path.basename(folder.rstrip('/'))}", meta)


# ------------------------------------------------------------------ writers (fixtures, tests)
def write_generic(path, irvec, O, fmt="spinor2x2"):
    """Write O (nR, ncomp, nw, nw) in wannierlib's 'generic' layout, or O (nR, 2, 2, nw, nw) as 'spinor2x2'."""
    import gzip
    op = gzip.open(path, "wt") if path.endswith(".gz") else open(path, "w")
    with op as f:
        for R, M in zip(irvec, O):
            nw = M.shape[-1]
            if fmt == "spinor2x2":
                for m in range(nw):
                    for n in range(nw):
                        for t in range(2):
                            for s in range(2):
                                v = M[s, t, m, n]
                                f.write(f"{R[0]:3d} {R[1]:3d} {R[2]:3d} {m + 1:3d} {n + 1:3d} {s + 1:3d} {t + 1:3d} "
                                        f"{v.real:20.8f} {v.imag:20.8f}\n")
            else:
                for n in range(nw):
                    for m in range(nw):
                        for c in range(M.shape[0]):
                            v = M[c, m, n]
                            f.write(f"{R[0]:3d} {R[1]:3d} {R[2]:3d} {m + 1:3d} {n + 1:3d} {c + 1:3d} "
                                    f"{v.real:20.8f} {v.imag:20.8f}\n")


def write_vector(path, irvec, O, comment=" written by qinetic: A(R)=<0m|r|Rn> in Ang, W90 r format", digits=8):
    """Write O (nR, 3, nw, nw) in the Wannier90 _r.dat layout (m fastest)."""
    nw = O.shape[-1]
    wd = digits + 6
    with open(path, "w") as f:
        f.write(comment + "\n" + f"{nw:12d}\n{len(irvec):12d}\n")
        for R, M in zip(irvec, O):
            for n in range(nw):
                for m in range(nw):
                    f.write(f"{R[0]:5d}{R[1]:5d}{R[2]:5d}{m + 1:5d}{n + 1:5d}" +
                            "".join(f"{M[a, m, n].real:{wd}.{digits}f}{M[a, m, n].imag:{wd}.{digits}f}"
                                    for a in range(3)) + "\n")
