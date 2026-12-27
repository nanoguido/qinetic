"""Three-dimensional first-principles imports on small synthetic inputs written here from known models:
  * Wannier90: a simple-cubic s band (E = e0 - 2t sum_i cos k_i a), a CsCl-type two-orbital model whose Wannier
    centres enter the position gauge, and the Weyl semimetal of tutorial 43 written to seedname_hr.dat and read back
    (the 3D injection current of the import equals that of the original table);
  * phonopy: a simple-cubic crystal with nearest-neighbour springs (closed-form dispersion and group velocities, a
    4 x 4 x 4 supercell, compact force constants) and a CsCl-type crystal (three acoustic zeros and the triply
    degenerate optical mode w^2 = 8 (k_L + 2 k_T) / (3 mu) at Gamma), Dulong-Petit and the RTA conductivity."""
import numpy as np
import pytest

from qinetic.engines import photogalvanic as PG
from qinetic.inputs import phonopy as PH
from qinetic.inputs import wannier90 as W90

A = 3.0                                                       # Angstrom, cubic lattice constant


def _write(tmp_path, name, H, cell, centres=None):
    seed = str(tmp_path / name)
    W90.write_hr(seed + "_hr.dat", H, digits=10)
    W90.write_win_cell(seed + ".win", cell)
    if centres is not None:
        W90.write_centres(seed + "_centres.xyz", centres)
    return seed


# ------------------------------------------------------------------ Wannier90
def test_wannier90_simple_cubic_band(tmp_path):
    e0, t = 0.3, 0.8
    H = {(0, 0, 0): np.array([[e0]])}
    for i in range(3):
        R = [0, 0, 0]; R[i] = 1
        H[tuple(R)] = np.array([[-t]]); H[tuple(-x for x in R)] = np.array([[-t]])
    tb = W90.load(_write(tmp_path, "sc", H, A * np.eye(3)), mu=0.1)
    assert isinstance(tb, PG.BlochTable) and tb.dim == 3
    k, wk = tb.grid(6, shift=0.5)
    assert k.shape == (216, 3) and np.isclose(wk * len(k) * (2 * np.pi) ** 3, (2 * np.pi / A) ** 3)
    E = np.linalg.eigvalsh(tb.H(k))[:, 0]
    assert np.allclose(E, e0 - 0.1 - 2 * t * np.sum(np.cos(k * A), -1), atol=1e-9)
    # centrosymmetric: no shift current
    s = PG.shift_current(tb, [1.0], N=4)
    assert all(np.max(np.abs(v)) == 0.0 for v in s["sigma"].values())      # one band: nothing to excite


def test_wannier90_cscl_centres(tmp_path):
    """Two orbitals at (0,0,0) and (a/2)(1,1,1) with eight nearest-neighbour bonds t and on-site +-m:
    E = +- sqrt(m^2 + (8 t cos(kx a/2) cos(ky a/2) cos(kz a/2))^2); the centres put the right phases on the bonds
    (position gauge): the off-diagonal element is real, 8 t prod cos(k_i a / 2)."""
    m, t = 0.5, 0.25
    H = {(0, 0, 0): np.diag([m, -m]).astype(complex)}
    for R in np.array(np.meshgrid([0, -1], [0, -1], [0, -1], indexing="ij")).reshape(3, -1).T:
        M = np.zeros((2, 2), complex); M[0, 1] = t
        Rt = tuple(int(x) for x in R)
        H[Rt] = H.get(Rt, 0) + M
        Rm = tuple(-x for x in Rt)
        H[Rm] = H.get(Rm, 0) + M.conj().T
    tb = W90.load(_write(tmp_path, "cscl", H, A * np.eye(3), centres=[[0, 0, 0], [A / 2] * 3]))
    assert np.allclose(tb.positions, [[0, 0, 0], [A / 2] * 3])
    k = np.random.default_rng(0).uniform(-2, 2, size=(20, 3))
    off = 8 * t * np.prod(np.cos(k * A / 2), -1)
    Hk = tb.H(k)
    assert np.allclose(Hk[:, 0, 1], off, atol=1e-9)                       # real: position gauge
    assert np.allclose(np.linalg.eigvalsh(Hk)[:, 1], np.sqrt(m ** 2 + off ** 2), atol=1e-9)


def test_wannier90_weyl_import_injection(tmp_path):
    """The 3D Weyl table of tutorial 43 through seedname_hr.dat: same injection tensor."""
    from test_photogalvanic import weyl_pair
    orig = weyl_pair(0.5)
    H = {R: M for R, M in zip(orig.Rs, orig.mats)}
    tb = W90.load(_write(tmp_path, "weyl", H, np.eye(3), centres=np.zeros((2, 3))))
    kw = dict(mu=0.5, N=16, shift=0.5, box=([0, 0, np.pi / 2], 1.0), broadening=0.1)
    a, b = PG.injection_current(orig, [0.8], **kw), PG.injection_current(tb, [0.8], **kw)
    assert np.allclose(a["eta"], b["eta"], atol=1e-10 * np.max(np.abs(a["eta"])))


# ------------------------------------------------------------------ phonopy
def _write_phonopy(tmp_path, lattice, frac, masses, n, bonds, compact=True):
    SL, sfrac, fc = PH.spring_force_constants(lattice, frac, n, bonds)
    nat = len(frac)
    ns = len(sfrac)
    cells = int(np.prod(n))
    rows = [j * cells for j in range(nat)]                     # the primitive atoms (phonopy order)
    sym = [f"X{j}" for j in range(nat)]
    PH.write_structure(str(tmp_path / "phonopy.yaml"), lattice, frac, sym, masses, np.diag(n), SL, sfrac,
                       [sym[j] for j in range(nat) for _ in range(cells)],
                       [masses[j] for j in range(nat) for _ in range(cells)])
    PH.write_force_constants(str(tmp_path / "FORCE_CONSTANTS"), fc[rows] if compact else fc,
                             rows if compact else None)
    assert ns == nat * cells
    return str(tmp_path / "phonopy.yaml")


def sc_closed(q, kL, kT, m):
    """w_a(q)^2 = (2/m) [k_L (1 - cos q_a a) + k_T sum_{b != a} (1 - cos q_b a)], a = x, y, z polarizations."""
    c = 1 - np.cos(q * A)
    w2 = np.stack([(2 / m) * (kL * c[..., a] + kT * (c.sum(-1) - c[..., a])) for a in range(3)], -1)
    return w2


def test_phonopy_simple_cubic_3d(tmp_path):
    kL, kT, m = 6.0, 1.5, 30.0
    path = _write_phonopy(tmp_path, A * np.eye(3), [[0, 0, 0]], [m], (4, 4, 4), [(A, kL, kT)])
    ph = PH.load(path)
    assert isinstance(ph, PH.PhononTable)
    q = np.random.default_rng(1).uniform(-1, 1, size=(30, 3))
    w2 = sc_closed(q, kL, kT, m)
    assert np.allclose(np.sort(ph.frequencies(q), -1) ** 2, np.sort(w2, -1), atol=1e-10)
    # group velocities: d w_a / d q_b = (k_b-dependent part) / (m w_a), compared as sorted sets per direction
    v = ph.group_velocities(q)
    w = np.sqrt(w2)
    for b in range(3):
        ref = np.stack([(A / m) * np.sin(q[:, b] * A) * (kL if a == b else kT) / w[:, a] for a in range(3)], -1)
        ref_sorted = np.take_along_axis(ref, np.argsort(w2, -1), -1)
        # modes are sorted by frequency in both; compare where the three frequencies are distinct
        dist = np.min(np.abs(np.diff(np.sort(w2, -1), axis=-1)), -1) > 1e-6
        assert np.allclose(v[b][dist], ref_sorted[dist], atol=1e-8)
    # Dulong-Petit and constant-tau RTA conductivity at high T: kappa_aa -> k_B tau <v_a^2> / V
    C = ph.heat_capacity([1e6], N=6)
    assert np.isclose(C[0], 3.0, rtol=1e-6)
    kap = ph.thermal_conductivity_rta([1e6], 1e-12, N=6)[0]
    qg, wq = ph.grid(6, 0.5)
    vg = ph.group_velocities(qg) * 2 * np.pi * PH.TO_THZ * 1e2
    ref = PH.KB_SI * 1e-12 / (A ** 3 * 1e-30) * np.sum(vg[0] ** 2) / len(qg)
    assert np.isclose(kap[0, 0], ref, rtol=1e-5)
    assert np.allclose(kap, kap[0, 0] * np.eye(3), rtol=0, atol=1e-10 * kap[0, 0])   # cubic


def test_phonopy_cscl_optical_gamma(tmp_path):
    kL, kT, m1, m2 = 5.0, 1.0, 20.0, 60.0
    d = A * np.sqrt(3) / 2
    path = _write_phonopy(tmp_path, A * np.eye(3), [[0, 0, 0], [0.5, 0.5, 0.5]], [m1, m2], (3, 3, 3),
                          [(d, kL, kT)], compact=False)
    ph = PH.load(path)
    w = ph.frequencies(np.zeros(3))
    mu = m1 * m2 / (m1 + m2)
    assert np.allclose(w[:3], 0.0, atol=1e-6)
    assert np.allclose(w[3:] ** 2, 8 * (kL + 2 * kT) / (3 * mu), rtol=1e-10)


def test_monolayer_still_2d(tmp_path):
    """A monolayer gives the 2D QuadraticModel as before; dimension=3 forces the 3D table with the same bands."""
    from test_first_principles_inputs import graphene_springs, write_supercell_files
    from qinetic.engines.diagonalize import colpa_grid
    lat, ref = graphene_springs()
    write_supercell_files(tmp_path, lat, compact=True)
    m2 = PH.load(str(tmp_path / "phonopy.yaml"))
    m3 = PH.load(str(tmp_path / "phonopy.yaml"), dimension=3)
    assert not isinstance(m2, PH.PhononTable) and isinstance(m3, PH.PhononTable)
    k = np.random.default_rng(2).uniform(-2, 2, size=(6, 2))
    w2 = np.sort(colpa_grid(m2.H(k), np.diag(m2.species.metric))[0][:, :6], -1)
    w3 = np.sort(m3.frequencies(np.c_[k, np.zeros(len(k))]), -1)
    assert np.allclose(w2, w3, atol=1e-9)
