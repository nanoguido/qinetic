"""
Harmonic force constants from phonopy (Togo and Tanaka, Scr. Mater. 108, 1 (2015); Togo, J. Phys. Soc. Jpn. 92,
012001 (2023)) as a phonon model of the package (models.phonons.build_phonons).

Files:
  phonopy.yaml (or phonopy_disp.yaml)  the structure: unit_cell (lattice rows in Angstrom, points with symbol,
      fractional coordinates and mass in amu), supercell_matrix, supercell (lattice, points); a primitive_matrix other
      than the identity is not supported (give the primitive cell as unit cell);
  FORCE_CONSTANTS  text: first line 'n_rows n_super' (full: n_rows = n_super; compact: n_rows = number of primitive
      atoms), then for every pair a line 'i j' (supercell indices from 1) and the 3x3 block Phi_{i a, j b} in eV/A^2;
  force_constants.hdf5  datasets 'force_constants' (n_rows, n_super, 3, 3) and, compact, 'p2s_map' (needs h5py).

Mapping.  Every supercell atom t is a unit-cell atom j shifted by a lattice vector R_t.  The block between the
unit-cell atom i (one representative row) and t is assigned to the bond (i, j, R) with R = R_t + S n the image of
smallest length |r_j + R - r_i| over the supercell translations S n; equidistant images share the block equally (the
minimum-image convention phonopy uses to interpolate the dynamical matrix).  The on-site blocks are rebuilt by
build_phonons from the acoustic sum rule.  Units: with Phi in eV/A^2 and masses in amu the model frequencies are in
sqrt(eV/A^2/amu); multiply by TO_THZ (= phonopy's VaspToTHz, nu = omega / 2 pi) for THz.
Dimension.  A monolayer (a1, a2 in the plane, a3 along z, no supercell repetition along a3) becomes a 2D phonon
QuadraticModel (models.phonons), the object of the QKTGrid engines.  Any other structure (bulk crystals, supercells
repeated along a3) becomes a three-dimensional PhononTable: the dynamical matrix in the position gauge,
    D_{ia,jb}(q) = sum_R Phi_{ia,jb}(R) e^{i q.(R + r_j - r_i)} / sqrt(m_i m_j),
frequencies, polarization vectors, group velocities (Hellmann-Feynman, degenerate modes diagonalized along each
direction as phonopy does), a 3D Monkhorst-Pack grid, the harmonic heat capacity and the RTA lattice thermal
conductivity kappa^{ab} = (1 / N V) sum_{q s} c_{qs} v^a_{qs} v^b_{qs} tau (constant tau; Srivastava, The Physics of
Phonons (1990), Ch. 6).  load(dimension=3) forces the 3D table for a monolayer as well.
"""
import itertools
import os
import re

import numpy as np

TO_THZ = 15.633302                    # sqrt(eV / (A^2 amu)) / (2 pi) in THz (phonopy's VaspToTHz)
THZ_TO_MEV = 4.135667696              # h x 1 THz in meV (CODATA 2018)
KB_MEV = 0.08617333262                # k_B in meV/K
KB_SI = 1.380649e-23                  # J/K


# ------------------------------------------------------------------ a small YAML reader for phonopy.yaml
def _scalar(s):
    s = s.strip()
    if s.startswith("[") and s.endswith("]"):
        return [_scalar(x) for x in s[1:-1].split(",") if x.strip()]
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        return s[1:-1]
    for t in (int, float):
        try:
            return t(s)
        except ValueError:
            pass
    return {"true": True, "false": False, "null": None, "~": None}.get(s.lower(), s)


def _strip_comment(line):
    out, q = [], None
    for ch in line:
        if q:
            q = None if ch == q else q
        elif ch in "\"'":
            q = ch
        elif ch == "#":
            break
        out.append(ch)
    return "".join(out).rstrip()


def _parse_block(lines, i, indent):
    """Parse lines[i:] at the given indentation into a dict or a list; returns (object, next index)."""
    if i < len(lines) and lines[i][0] == indent and lines[i][1].startswith("- "):
        out = []
        while i < len(lines) and lines[i][0] == indent and lines[i][1].startswith("- "):
            body = lines[i][1][2:]
            if re.match(r"^[^\[\"']+?:(\s|$)", body):            # a mapping inside the list item
                sub = [(indent + 2, body)]
                j = i + 1
                while j < len(lines) and lines[j][0] > indent:
                    sub.append(lines[j]); j += 1
                obj, _ = _parse_block(sub, 0, indent + 2)
                out.append(obj); i = j
            else:
                out.append(_scalar(body)); i += 1
        return out, i
    out = {}
    while i < len(lines) and lines[i][0] == indent:
        key, _, rest = lines[i][1].partition(":")
        key = key.strip().strip("\"'")
        if rest.strip():
            out[key] = _scalar(rest); i += 1
        elif i + 1 < len(lines) and (lines[i + 1][0] > indent or
                                     (lines[i + 1][0] == indent and lines[i + 1][1].startswith("- "))):
            out[key], i = _parse_block(lines, i + 1, lines[i + 1][0])
        else:
            out[key] = None; i += 1
    return out, i


def read_yaml(path):
    """phonopy.yaml as nested dicts and lists (PyYAML when installed, else the small reader above)."""
    try:
        import yaml
        with open(path) as f:
            return yaml.safe_load(f)
    except ImportError:
        pass
    lines = []
    with open(path) as f:
        for raw in f:
            s = _strip_comment(raw.rstrip("\n"))
            if s.strip() and not s.strip().startswith("---"):
                lines.append((len(s) - len(s.lstrip(" ")), s.strip()))
    obj, _ = _parse_block(lines, 0, lines[0][0] if lines else 0)
    return obj


def _cell(block):
    lat = np.array(block["lattice"], float)
    pts = block["points"]
    frac = np.array([p["coordinates"] for p in pts], float)
    sym = [p.get("symbol", "X") for p in pts]
    mass = np.array([p.get("mass", np.nan) for p in pts], float)
    return lat, frac, sym, mass


def read_structure(path):
    """Unit cell (lattice, fractional coordinates, symbols, masses), supercell matrix and supercell of phonopy.yaml."""
    y = read_yaml(path)
    pm = y.get("primitive_matrix")
    if pm is not None and not np.allclose(np.array(pm, float), np.eye(3)):
        raise ValueError(f"{path}: primitive_matrix != identity is not supported (use the primitive cell as unit cell)")
    out = dict(unit=_cell(y["unit_cell"]), supercell_matrix=np.array(y["supercell_matrix"], float))
    if "supercell" in y:
        out["supercell"] = _cell(y["supercell"])
    return out


# ------------------------------------------------------------------ force constants
def read_force_constants(path):
    """(fc (n_rows, n_super, 3, 3), rows: the supercell index (from 0) of every row) from FORCE_CONSTANTS or
    force_constants.hdf5."""
    if path.endswith(".hdf5") or path.endswith(".h5"):
        import h5py                                                  # optional dependency
        with h5py.File(path, "r") as f:
            fc = np.array(f["force_constants"], float)
            rows = np.array(f["p2s_map"], int) if "p2s_map" in f else np.arange(fc.shape[0])
        return fc, rows
    with open(path) as f:
        tok = f.read().split()
    n_rows, n_super = int(tok[0]), int(tok[1])
    fc = np.zeros((n_rows, n_super, 3, 3))
    rows = -np.ones(n_rows, int)
    pos, seen = 2, {}
    for _ in range(n_rows * n_super):
        s, t = int(tok[pos]) - 1, int(tok[pos + 1]) - 1
        blk = np.array(tok[pos + 2:pos + 11], float).reshape(3, 3)
        pos += 11
        r = seen.setdefault(s, len(seen))
        rows[r] = s
        fc[r, t] = blk
    return fc, rows


def write_force_constants(path, fc, rows=None):
    """FORCE_CONSTANTS text file (phonopy's format) from fc (n_rows, n_super, 3, 3)."""
    fc = np.asarray(fc, float)
    rows = np.arange(fc.shape[0]) if rows is None else np.asarray(rows, int)
    with open(path, "w") as f:
        f.write(f"{fc.shape[0]:4d}{fc.shape[1]:4d}\n")
        for r, s in enumerate(rows):
            for t in range(fc.shape[1]):
                f.write(f"{s + 1:4d}{t + 1:4d}\n")
                for row in fc[r, t]:
                    f.write("".join(f"{x:22.15f}" for x in row) + "\n")


def write_structure(path, lattice, frac, symbols, masses, supercell_matrix, super_lattice, super_frac,
                    super_symbols, super_masses):
    """A minimal phonopy.yaml with unit_cell, supercell_matrix and supercell (the keys read_structure needs)."""
    def cell(name, lat, fr, sy, ms):
        s = f"{name}:\n  lattice:\n"
        s += "".join(f"  - [ {a[0]:.15f}, {a[1]:.15f}, {a[2]:.15f} ] # {ax}\n" for a, ax in zip(lat, "abc"))
        s += "  points:\n"
        for i, (x, sym, m) in enumerate(zip(fr, sy, ms)):
            s += f"  - symbol: {sym} # {i + 1}\n    coordinates: [ {x[0]:.15f}, {x[1]:.15f}, {x[2]:.15f} ]\n"
            s += f"    mass: {m:.6f}\n"
        return s
    with open(path, "w") as f:
        f.write("# written by qinetic (inputs.phonopy.write_structure): structure only, not the output of a phonopy run\n")
        f.write("phonopy:\n  frequency_unit_conversion_factor: 15.633302\n")
        f.write("\nprimitive_matrix:\n" + "".join(f"- [ {r[0]:g}, {r[1]:g}, {r[2]:g} ]\n" for r in np.eye(3)))
        f.write("\nsupercell_matrix:\n" + "".join(f"- [ {int(r[0])}, {int(r[1])}, {int(r[2])} ]\n"
                                                    for r in np.asarray(supercell_matrix)))
        f.write("\n" + cell("unit_cell", lattice, frac, symbols, masses))
        f.write("\n" + cell("supercell", super_lattice, super_frac, super_symbols, super_masses))


# ------------------------------------------------------------------ to the package
def supercell_map(unit_lattice, unit_frac, super_lattice, super_frac, tol=1e-5):
    """For every supercell atom: (unit-cell atom j, lattice vector R (3 integers)) with r_t = r_j + R.A."""
    A = np.asarray(unit_lattice, float)
    r_unit = np.asarray(unit_frac, float) @ A
    r_sup = np.asarray(super_frac, float) @ np.asarray(super_lattice, float)
    Ai = np.linalg.inv(A)
    out = []
    for r in r_sup:
        for j, rj in enumerate(r_unit):
            x = (r - rj) @ Ai
            if np.all(np.abs(x - np.round(x)) < tol):
                out.append((j, tuple(int(v) for v in np.round(x))))
                break
        else:
            raise ValueError(f"supercell atom at {r} is not a lattice translate of a unit-cell atom")
    return out


def bond_blocks(structure, fc, rows, tol=1e-5):
    """[(i, j, R (3 ints), weight-shared 3x3 block)] of every bond from one representative row per unit-cell atom,
    minimum image over the supercell translations (module docstring); the on-site blocks (i, i, 0) are left out."""
    A, frac, _, _ = structure["unit"]
    if "supercell" in structure:
        SL, sfrac, _, _ = structure["supercell"]
    else:
        raise ValueError("phonopy.yaml without a supercell section")
    S = np.asarray(structure["supercell_matrix"], float)
    smap = supercell_map(A, frac, SL, sfrac, tol)
    r_unit = frac @ A
    blocks = []
    done = set()
    for r_idx, s in enumerate(rows):
        i, R0 = smap[s]
        if i in done:
            continue
        done.add(i)
        for t, (j, Rt) in enumerate(smap):
            Rrel = np.array(Rt) - np.array(R0)
            cands = []
            for n in itertools.product((-1, 0, 1), repeat=3):
                R = Rrel + np.array(n) @ S.astype(int)
                cands.append((np.linalg.norm(r_unit[j] + R @ A - r_unit[i]), tuple(int(x) for x in R)))
            dmin = min(c[0] for c in cands)
            imgs = sorted({c[1] for c in cands if c[0] < dmin + tol})
            for R in imgs:
                if i == j and R == (0, 0, 0):
                    continue
                blocks.append((i, j, R, fc[r_idx, t] / len(imgs)))
    if len(done) != len(frac):
        raise ValueError("the force constants have no row for some unit-cell atom")
    return blocks


# ------------------------------------------------------------------ 3D phonons
class PhononTable:
    """
    Harmonic phonons of a three-dimensional crystal from force-constant bond blocks (module docstring).
    lattice (3, 3) rows a_i (Angstrom); positions (n, 3) Cartesian (Angstrom); masses (n,) amu;
    blocks [(i, j, R (3 ints), Phi (3, 3))] every off-site block (eV/A^2), on-site blocks from the acoustic sum rule.
    Frequencies in sqrt(eV/A^2/amu) (x TO_THZ for THz, nu = omega / 2 pi), wave vectors in 1/Angstrom.
    """

    def __init__(self, lattice, positions, masses, blocks, name="phonons"):
        from ..engines.photogalvanic import BlochTable
        self.lattice = np.asarray(lattice, float)
        self.positions = np.asarray(positions, float).reshape(-1, 3)
        self.masses = np.asarray(masses, float)
        self.n_atoms = len(self.masses)
        self.n_modes = 3 * self.n_atoms
        self.name = name
        n = self.n_atoms
        Phi = {}
        onsite = np.zeros((n, 3, 3))
        for i, j, R, X in blocks:
            R = tuple(int(x) for x in R)
            if i == j and R == (0, 0, 0):
                continue
            Phi.setdefault(R, np.zeros((n, 3, n, 3)))[i, :, j, :] += X
            onsite[i] -= X
        Phi.setdefault((0, 0, 0), np.zeros((n, 3, n, 3)))
        for i in range(n):
            Phi[(0, 0, 0)][i, :, i, :] += onsite[i]
        s = 1.0 / np.sqrt(np.repeat(self.masses, 3))
        D = {R: (M.reshape(3 * n, 3 * n) * s[:, None] * s[None, :]).astype(complex) for R, M in Phi.items()}
        for R in list(D):                                                # every R with its partner -R
            D.setdefault(tuple(-x for x in R), np.zeros_like(D[R]))
        D = {R: 0.5 * (M + D[tuple(-x for x in R)].conj().T) for R, M in D.items()}   # D(-R) = D(R)^dag exactly
        self.table = BlochTable(D, self.lattice, np.repeat(self.positions, 3, axis=0), name=name)
        self.dim = 3
        self.recip = self.table.recip
        self.volume = abs(np.linalg.det(self.lattice))                   # Angstrom^3

    def dynamical_matrix(self, q):
        return self.table.H(q)

    def modes(self, q):
        """Frequencies (..., 3n) ascending (negative for unstable modes: -sqrt|w^2|) and polarization vectors."""
        w2, e = np.linalg.eigh(self.dynamical_matrix(q))
        return np.sign(w2) * np.sqrt(np.abs(w2)), e

    def frequencies(self, q):
        return self.modes(q)[0]

    def group_velocities(self, q, tol=1e-7):
        """v^a_s(q) = <e_s| d_a D |e_s> / (2 w_s) (Angstrom x frequency unit), shape (3, ..., 3n); degenerate modes
        (|w^2_s - w^2_s'| < tol max w^2) are rotated to diagonalize d_a D inside the multiplet, direction by
        direction.  Zero for w = 0."""
        q = np.asarray(q, float)
        D, dD, _ = self.table.derivatives(q)
        w2, e = np.linalg.eigh(D)
        w = np.sqrt(np.abs(w2))
        flat_e = e.reshape(-1, self.n_modes, self.n_modes)
        flat_w2 = w2.reshape(-1, self.n_modes)
        scale = max(float(np.max(np.abs(w2))), 1e-300)
        out = np.zeros((3,) + w2.shape)
        for a in range(3):
            M = np.conj(np.swapaxes(e, -1, -2)) @ dD[a] @ e                 # d_a D in the mode basis
            Mf = M.reshape(-1, self.n_modes, self.n_modes)
            va = np.real(np.diagonal(Mf, axis1=-2, axis2=-1)).copy()
            for x in range(len(Mf)):
                s = 0
                while s < self.n_modes:
                    t = s + 1
                    while t < self.n_modes and abs(flat_w2[x, t] - flat_w2[x, s]) < tol * scale:
                        t += 1
                    if t - s > 1:
                        va[x, s:t] = np.linalg.eigvalsh(Mf[x, s:t, s:t])
                    s = t
            out[a] = va.reshape(w2.shape)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(w > 0, out / (2 * np.where(w > 0, w, 1.0)), 0.0)

    def grid(self, N, shift=0.0):
        """Monkhorst-Pack q grid of the Brillouin zone (N: int or three ints) and the weight 1/N_q of each point."""
        q, wq = self.table.grid(N, shift)
        return q, np.full(len(q), 1.0 / len(q))

    def energies_meV(self, q):
        return self.frequencies(q) * TO_THZ * THZ_TO_MEV

    def heat_capacity(self, T, N=12, shift=0.5):
        """Harmonic heat capacity per cell in units of k_B, C = sum_qs x^2 e^x / (e^x - 1)^2 / N_q, x = hbar w / k_B T
        (T in kelvin); -> 3 n_atoms at high T (Dulong-Petit)."""
        q, wq = self.grid(N, shift)
        E = self.energies_meV(q)
        out = []
        for TT in np.atleast_1d(T):
            x = np.where(E > 0, E / (KB_MEV * TT), np.inf)
            with np.errstate(over="ignore", invalid="ignore"):
                c = np.where(np.isfinite(x), x ** 2 * np.exp(-x) / np.expm1(-x) ** 2, 0.0)
            out.append(float(np.sum(c * wq[:, None])))
        return np.array(out)

    def velocity_products(self, q, tol=1e-7):
        """G^{ab}_s(q) = sum_{s' in N(s)} <e_s|d_a D|e_s'> <e_s'|d_b D|e_s> / (4 w_s^2), the gauge-invariant product
        v^a v^b of mode s (N(s) its degenerate multiplet; = v^a_s v^b_s for a single mode), shape (3, 3, ..., 3n),
        in (Angstrom x frequency unit)^2.  Zero for w = 0."""
        q = np.asarray(q, float)
        D, dD, _ = self.table.derivatives(q)
        w2, e = np.linalg.eigh(D)
        ed = np.conj(np.swapaxes(e, -1, -2))
        M = [ed @ X @ e for X in dD]
        scale = max(float(np.max(np.abs(w2))), 1e-300)
        same = np.abs(w2[..., :, None] - w2[..., None, :]) < tol * scale
        G = np.zeros((3, 3) + w2.shape)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = np.where(w2 > 0, 1.0 / (4 * np.where(w2 > 0, w2, 1.0)), 0.0)
        for a in range(3):
            for b in range(3):
                G[a, b] = np.real(np.einsum("...st,...ts->...s", np.where(same, M[a], 0.0), M[b])) * inv
        return G

    def thermal_conductivity_rta(self, T, tau, N=12, shift=0.5):
        """Lattice thermal conductivity tensor (W/m/K) in the relaxation-time approximation with a constant tau (s):
        kappa^{ab} = k_B / (N_q V) sum_qs c_qs v^a v^b tau, c = x^2 e^x / (e^x - 1)^2 (velocity_products for
        degenerate modes).  Shape (n_T, 3, 3)."""
        q, wq = self.grid(N, shift)
        E = self.energies_meV(q)
        G = self.velocity_products(q) * (2 * np.pi * TO_THZ * 1e2) ** 2   # (m/s)^2 (Angstrom THz = 100 m/s)
        out = []
        for TT in np.atleast_1d(T):
            x = np.where(E > 0, E / (KB_MEV * TT), np.inf)
            with np.errstate(over="ignore", invalid="ignore"):
                c = np.where(np.isfinite(x), x ** 2 * np.exp(-x) / np.expm1(-x) ** 2, 0.0)
            out.append(KB_SI * tau / (self.volume * 1e-30) * np.einsum("qs,abqs->ab", c * wq[:, None], G))
        return np.array(out)


def _is_2d(A, S):
    return bool(np.allclose(S[2], [0, 0, 1]) and np.allclose(S[:2, 2], 0) and np.allclose(A[:2, 2], 0)
                and np.allclose(A[2, :2], 0))


def load(structure_path, force_constants=None, directions="xyz", w0=1.0, name=None, raman=None, dimension=None):
    """
    The phonon model of a phonopy calculation.
    structure_path  : phonopy.yaml (unit cell, supercell matrix and supercell)
    force_constants : FORCE_CONSTANTS or force_constants.hdf5 (default: FORCE_CONSTANTS next to the yaml file)
    dimension       : 2 (QuadraticModel of a monolayer, for the QKTGrid engines), 3 (PhononTable), default: 2 when
                      the structure is a monolayer (no bonds and no supercell repetition along a3), else 3
    directions, w0, raman : as models.phonons.build_phonons (2D only).  Frequencies in sqrt(eV/A^2/amu) (x TO_THZ).
    """
    from ..models.lattice import Lattice
    from ..models.phonons import build_phonons
    st = read_structure(structure_path)
    if force_constants is None:
        force_constants = os.path.join(os.path.dirname(os.path.abspath(structure_path)), "FORCE_CONSTANTS")
    fc, rows = read_force_constants(force_constants)
    A, frac, sym, mass = st["unit"]
    S = st["supercell_matrix"]
    if np.any(~np.isfinite(mass)):
        raise ValueError("phonopy.yaml: every unit-cell point needs a mass")
    blocks = bond_blocks(st, fc, rows)
    flat = _is_2d(A, S) and not any(R[2] != 0 for _, _, R, _ in blocks)
    dimension = dimension or (2 if flat else 3)
    r = frac @ A
    nm = name or os.path.basename(structure_path)
    if dimension == 3:
        model = PhononTable(A, r, mass, blocks, name=nm)
        model.extra = dict(phonopy=dict(structure=structure_path, force_constants=force_constants, to_THz=TO_THZ),
                           symbols=list(sym))
        return model
    if not _is_2d(A, S):
        raise ValueError("a 2D model needs a1, a2 in the plane, a3 along z and no supercell repetition along a3")
    if not flat:
        raise ValueError("bonds along a3: not a 2D model (use dimension=3)")
    lat = Lattice(A[0, :2], A[1, :2], r[:, :2], names=[f"{s}{i + 1}" for i, s in enumerate(sym)], z=r[:, 2])
    model = build_phonons(lat, mass, [(i, j, R[0], R[1], X) for i, j, R, X in blocks], directions=directions,
                          w0=w0, name=nm, raman=raman)
    model.extra.update(phonopy=dict(structure=structure_path, force_constants=force_constants, to_THz=TO_THZ))
    return model


# ------------------------------------------------------------------ writers of synthetic supercells (examples, tests)
def supercell(lattice, frac, n):
    """Diagonal supercell n = (n1, n2, n3) in phonopy's atom order (atom by atom, lattice points inside):
    (super lattice, super fractional coordinates, map [(unit atom j, (m1, m2, m3))])."""
    n = np.asarray(n, int)
    SL = np.diag(n) @ np.asarray(lattice, float)
    sfrac, smap = [], []
    for j, f in enumerate(np.asarray(frac, float)):
        for m in itertools.product(*[range(x) for x in n]):
            sfrac.append((f + np.array(m)) / n); smap.append((j, m))
    return SL, np.array(sfrac), smap


def spring_force_constants(lattice, frac, n, bonds, cutoff_tol=1e-6):
    """Full force constants (n_super, n_super, 3, 3) of central springs on the diagonal supercell n: bonds =
    [(distance, k_L, k_T)] (eV/A^2), the block of a pair at distance |d| equal to a listed one is
    -[k_L e e^T + k_T (1 - e e^T)], e = d / |d|, with the minimum images of the supercell; on-site blocks from the
    acoustic sum rule.  Returns (super lattice, super frac, fc)."""
    SL, sfrac, _ = supercell(lattice, frac, n)
    rc = sfrac @ SL
    ns = len(rc)
    fc = np.zeros((ns, ns, 3, 3))
    for s in range(ns):
        for t in range(ns):
            if s == t:
                continue
            for m in itertools.product((-1, 0, 1), repeat=3):
                d = rc[t] + np.array(m) @ SL - rc[s]
                dist = np.linalg.norm(d)
                for (b, kL, kT) in bonds:
                    if abs(dist - b) < cutoff_tol:
                        e = d / dist
                        fc[s, t] -= kL * np.outer(e, e) + kT * (np.eye(3) - np.outer(e, e))
        fc[s, s] = -fc[s].sum(0)
    return SL, sfrac, fc
