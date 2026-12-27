"""Wannier90 and phonopy imports (inputs.wannier90, inputs.phonopy) on small synthetic files written here from known
tight-binding and spring models: the imported models reproduce the original bands."""
import numpy as np
import pytest

from qinetic.engines import photogalvanic as PG
from qinetic.inputs import phonopy as PH
from qinetic.inputs import wannier90 as W90
from qinetic.models.lattice import Lattice
from qinetic.models.phonons import build_phonons, spring_block
from qinetic.models.quadratic import build_quadratic

A_CC = 1.42                                                   # Angstrom
S3 = np.sqrt(3)


def haldane_graphene(De=0.4, t=-2.7, t2=0.1, phi=np.pi / 2):
    """Graphene-like lattice (nearest-neighbour distance 1.42 A): staggered potential, nearest and Haldane
    next-nearest hoppings, eV."""
    lat = Lattice(A_CC * np.array([S3, 0.0]), A_CC * np.array([S3 / 2, 1.5]), A_CC * np.array([[0.0, 0.0], [0.0, -1.0]]))
    nn = [(0, 1, 0, 0, t), (0, 1, -1, 1, t), (0, 1, 0, 1, t)]
    e = t2 * np.exp(1j * phi)
    nnn = []
    for (n1, n2) in [(1, 0), (-1, 1), (0, -1)]:
        nnn.append((0, 0, n1, n2, e)); nnn.append((1, 1, n1, n2, np.conj(e)))
    return build_quadratic(lat, onsite=[(0, De), (1, -De)], hoppings=nn + nnn, statistics="fermi",
                           charges={"charge": [1, 1]})


def _write_w90(tmp_path, model, digits=10, deg=None):
    H3 = {(R[0], R[1], 0): M for R, M in model.hoppings.items()}
    seed = str(tmp_path / "graphene")
    W90.write_hr(seed + "_hr.dat", H3, degeneracies=deg, digits=digits)
    cell = np.zeros((3, 3)); cell[0, :2] = model.lattice.a1; cell[1, :2] = model.lattice.a2; cell[2, 2] = 15.0
    W90.write_win_cell(seed + ".win", cell)
    W90.write_centres(seed + "_centres.xyz", np.c_[model.positions, np.zeros(2)], atoms=[("C", [0, 0, 0])])
    return seed


def _random_k(n=7, seed=0):
    return np.random.default_rng(seed).uniform(-3, 3, size=(n, 2))


def test_wannier90_round_trip(tmp_path):
    m = haldane_graphene()
    deg = {R: 2 for R in [(1, 0, 0), (-1, 0, 0)]}             # Wigner-Seitz weights are divided out on reading
    seed = _write_w90(tmp_path, m, deg=deg)
    w = W90.load(seed)
    k = _random_k()
    assert np.allclose(np.linalg.eigvalsh(w.H(k)), np.linalg.eigvalsh(m.H(k)), atol=1e-9)
    assert np.allclose(w.positions, m.positions)
    # same shift current (positions enter through the position gauge)
    a, b = (PG.shift_current(PG.BlochTable.from_model(x), [5.0], N=24, broadening=0.3, components=["yyy"])
            for x in (m, w))
    assert np.allclose(a["sigma"]["yyy"], b["sigma"]["yyy"], rtol=1e-7)


def test_wannier90_six_digit_files(tmp_path):
    """Wannier90's own format keeps 6 decimals: the bands agree to the rounding of the file."""
    m = haldane_graphene()
    w = W90.load(_write_w90(tmp_path, m, digits=6))
    k = _random_k()
    n_terms = sum(np.count_nonzero(M) for M in m.hoppings.values())
    assert np.max(np.abs(np.linalg.eigvalsh(w.H(k)) - np.linalg.eigvalsh(m.H(k)))) < n_terms * 0.5e-6 * np.sqrt(2)


def test_wannier90_three_dimensional_model(tmp_path):
    """A model with hoppings along a3 becomes a 3D BlochTable."""
    sz = np.diag([1.0, -1.0]); sx = np.array([[0, 1], [1, 0]])
    H = {(0, 0, 0): sz, (0, 0, 1): 0.5 * sz + 0.2 * sx, (0, 0, -1): 0.5 * sz + 0.2 * sx, (1, 0, 0): 0.3 * sx,
         (-1, 0, 0): 0.3 * sx}
    W90.write_hr(str(tmp_path / "w_hr.dat"), H, digits=10)
    tb = W90.load(str(tmp_path / "w"), cell=np.diag([2.0, 2.0, 3.0]))
    assert isinstance(tb, PG.BlochTable) and tb.dim == 3
    k = np.array([0.3, -0.2, 0.7])
    ref = sum(M * np.exp(1j * k @ (np.array(R) * [2.0, 2.0, 3.0])) for R, M in H.items())
    assert np.allclose(np.linalg.eigvalsh(tb.H(k)), np.linalg.eigvalsh(ref), atol=1e-9)


# ------------------------------------------------------------------ phonopy
def graphene_springs(kL=25.0, kT=8.0, kZ=3.0, mass=12.011):
    """Graphene-like phonons: nearest-neighbour springs (eV/A^2) on the honeycomb lattice, carbon masses."""
    lat = Lattice(A_CC * np.array([S3, 0.0]), A_CC * np.array([S3 / 2, 1.5]), A_CC * np.array([[0.0, 0.0], [0.0, -1.0]]))
    blocks = [(i, j, n1, n2, spring_block(d, kL, kT, kZ)) for i, j, n1, n2, d in lat.shell(1)]
    return lat, build_phonons(lat, [mass, mass], blocks, directions="xyz")


def write_supercell_files(tmp_path, lat, kL=25.0, kT=8.0, kZ=3.0, mass=12.011, n=4, compact=False):
    """phonopy.yaml and FORCE_CONSTANTS of an n x n x 1 supercell with the same springs."""
    A = np.zeros((3, 3)); A[0, :2] = lat.a1; A[1, :2] = lat.a2; A[2, 2] = 12.0
    frac_u = np.c_[(lat.sites @ np.linalg.inv(A[:2, :2])), np.zeros(lat.n)]
    S = np.diag([n, n, 1])
    SL = S @ A
    sfrac, smap = [], []
    for j in range(lat.n):                                   # phonopy order: atom by atom, lattice points inside
        for n1 in range(n):
            for n2 in range(n):
                sfrac.append((frac_u[j] + [n1, n2, 0]) / [n, n, 1]); smap.append((j, n1, n2))
    sfrac = np.array(sfrac); rc = sfrac @ SL
    ns = len(sfrac)
    fc = np.zeros((ns, ns, 3, 3))
    for s in range(ns):
        for t in range(ns):
            if s == t:
                continue
            for m1 in (-1, 0, 1):
                for m2 in (-1, 0, 1):
                    d = rc[t] + m1 * SL[0] + m2 * SL[1] - rc[s]
                    if abs(np.linalg.norm(d) - A_CC) < 1e-6:
                        fc[s, t] += spring_block(d[:2], kL, kT, kZ)
        fc[s, s] = -fc[s].sum(0)
    PH.write_structure(str(tmp_path / "phonopy.yaml"), A, frac_u, ["C"] * lat.n, [mass] * lat.n, S, SL, sfrac,
                       ["C"] * ns, [mass] * ns)
    rows = [0, n * n] if compact else None                    # compact: the primitive atoms only
    PH.write_force_constants(str(tmp_path / "FORCE_CONSTANTS"), fc[rows] if compact else fc, rows)
    return fc


@pytest.mark.parametrize("compact", [False, True])
def test_phonopy_round_trip(tmp_path, compact):
    lat, ref = graphene_springs()
    write_supercell_files(tmp_path, lat, compact=compact)
    m = PH.load(str(tmp_path / "phonopy.yaml"))
    k = _random_k()
    from qinetic.engines.diagonalize import colpa_grid
    w = lambda mod: np.sort(colpa_grid(mod.H(k), np.diag(mod.species.metric))[0][:, :6], -1)
    assert np.allclose(w(m), w(ref), atol=1e-9)


def test_yaml_reader_without_pyyaml(tmp_path, monkeypatch):
    lat, _ = graphene_springs()
    write_supercell_files(tmp_path, lat)
    import builtins
    real = builtins.__import__

    def no_yaml(name, *a, **kw):
        if name == "yaml":
            raise ImportError
        return real(name, *a, **kw)
    monkeypatch.setattr(builtins, "__import__", no_yaml)
    y = PH.read_yaml(str(tmp_path / "phonopy.yaml"))
    assert np.allclose(y["supercell_matrix"], np.diag([4, 4, 1]))
    assert len(y["supercell"]["points"]) == 32 and y["unit_cell"]["points"][1]["symbol"] == "C"
    assert abs(y["unit_cell"]["points"][0]["mass"] - 12.011) < 1e-9


def test_phonopy_hdf5(tmp_path):
    h5py = pytest.importorskip("h5py")
    lat, ref = graphene_springs()
    fc = write_supercell_files(tmp_path, lat)
    with h5py.File(tmp_path / "force_constants.hdf5", "w") as f:
        f.create_dataset("force_constants", data=fc[[0, 16]]); f.create_dataset("p2s_map", data=[0, 16])
    m = PH.load(str(tmp_path / "phonopy.yaml"), str(tmp_path / "force_constants.hdf5"))
    k = _random_k()
    assert np.allclose(m.H(k), PH.load(str(tmp_path / "phonopy.yaml")).H(k), atol=1e-12)
