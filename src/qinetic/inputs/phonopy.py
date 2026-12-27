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
The package's lattices are two-dimensional: the supercell must not repeat the cell along a3 (monolayers).
"""
import itertools
import os
import re

import numpy as np

TO_THZ = 15.633302                    # sqrt(eV / (A^2 amu)) / (2 pi) in THz (phonopy's VaspToTHz)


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


def load(structure_path, force_constants=None, directions="xyz", w0=1.0, name=None, raman=None):
    """
    The phonon QuadraticModel of a phonopy calculation.
    structure_path  : phonopy.yaml (unit cell, supercell matrix and supercell)
    force_constants : FORCE_CONSTANTS or force_constants.hdf5 (default: FORCE_CONSTANTS next to the yaml file)
    directions, w0, raman : as models.phonons.build_phonons.  Frequencies in sqrt(eV/A^2/amu) (x TO_THZ for THz).
    """
    from ..models.lattice import Lattice
    from ..models.phonons import build_phonons
    st = read_structure(structure_path)
    if force_constants is None:
        force_constants = os.path.join(os.path.dirname(os.path.abspath(structure_path)), "FORCE_CONSTANTS")
    fc, rows = read_force_constants(force_constants)
    A, frac, sym, mass = st["unit"]
    S = st["supercell_matrix"]
    if not (np.allclose(S[2], [0, 0, 1]) and np.allclose(S[:2, 2], 0) and np.allclose(A[:2, 2], 0)
            and np.allclose(A[2, :2], 0)):
        raise ValueError("a 2D model needs a1, a2 in the plane, a3 along z and no supercell repetition along a3")
    if np.any(~np.isfinite(mass)):
        raise ValueError("phonopy.yaml: every unit-cell point needs a mass")
    blocks = bond_blocks(st, fc, rows)
    if any(R[2] != 0 for _, _, R, _ in blocks):
        raise ValueError("bonds along a3: not a 2D model")
    r = frac @ A
    lat = Lattice(A[0, :2], A[1, :2], r[:, :2], names=[f"{s}{i + 1}" for i, s in enumerate(sym)], z=r[:, 2])
    model = build_phonons(lat, mass, [(i, j, R[0], R[1], X) for i, j, R, X in blocks], directions=directions,
                          w0=w0, name=name or os.path.basename(structure_path), raman=raman)
    model.extra.update(phonopy=dict(structure=structure_path, force_constants=force_constants, to_THz=TO_THZ))
    return model
