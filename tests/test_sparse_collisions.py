"""Sparse collision operators and iterative solvers (engines/linalg.py): every sparse path equals the dense one
(operators to 1e-12, solutions to 1e-10), conservation laws survive (particle number of elastic channels, crystal
momentum of normal three-phonon processes, carrier-phonon momentum of the drag operator), the parallel builds equal
the serial ones, and the Krylov time evolution equals the eigenmode expansion."""
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from qinetic.engines import electron_phonon as EP
from qinetic.engines import interspecies as IS
from qinetic.engines import lifetimes as LT
from qinetic.engines import linalg as LA
from qinetic.engines import phonon_scattering as PS
from qinetic.engines import time_dependent as TD
from qinetic.models.lattice import preset
from qinetic.models.phonons import build_phonons, spring_block

RTOL = 1e-10


def close(a, b, rtol=RTOL):
    a = a.toarray() if sp.issparse(a) else np.asarray(a)
    b = b.toarray() if sp.issparse(b) else np.asarray(b)
    return np.max(np.abs(a - b)) <= rtol * max(np.max(np.abs(b)), 1e-300)


@pytest.fixture(scope="module")
def phonon_grid():
    lat = preset("square")
    blocks = [(i, j, a, b, spring_block(d, kL=2.0)) for (i, j, a, b, d) in lat.shell(1)] + \
             [(i, j, a, b, spring_block(d, kL=1.0)) for (i, j, a, b, d) in lat.shell(2)]
    dyn = PS.Dynamics(build_phonons(lat, [1.0], blocks, directions="xy"))
    st = PS.grid_states(dyn, 11, sigma=0.25)
    bonds = PS.cubic_bonds(lat, {1: 6.0, 2: 3.0})
    tr = PS.ThreePhononTriples(st, dyn, bonds, workers=1)
    return lat, dyn, st, bonds, tr


# ---------------------------------------------------------------------- linalg
def test_symmetric_solver_and_null_space():
    rng = np.random.default_rng(3)
    n = 60
    X = rng.normal(size=(n, n))
    S = X @ X.T + n * np.eye(n)
    S[np.abs(S) < 2.0] = 0.0                                         # a sparse SPD matrix
    S = 0.5 * (S + S.T) + n * np.eye(n)
    B = rng.normal(size=(n, 3))
    ref = np.linalg.solve(S, B)
    for method in ("cg", "minres", "splu"):
        assert close(LA.SymmetricSolver(sp.csr_matrix(S), method).solve(B), ref)
    # a Laplacian (zero mode: the constant) solved by projection
    L = -np.ones((n, n)) + n * np.eye(n)
    b = rng.normal(size=n)
    x = LA.SymmetricSolver(sp.csr_matrix(L), "cg", null=np.ones((n, 1))).solve(b)
    bp = b - b.mean()
    assert np.allclose(L @ x, bp, atol=1e-11 * np.abs(bp).max()) and abs(x.sum()) < 1e-10 * np.abs(x).max()
    assert [len(i) for i in LA.number_conserving_blocks(sp.block_diag([L, L], "csr"))] == [n, n]


def test_expm_action_against_expm():
    from scipy.linalg import expm
    rng = np.random.default_rng(4)
    X = rng.normal(size=(30, 30))
    A = X @ X.T / 30
    v = rng.normal(size=30)
    t = np.linspace(0.0, 2.0, 9)
    ref = np.stack([expm(-tt * A) @ v for tt in t])
    assert close(LA.expm_action(sp.csr_matrix(A), v, t), ref, 1e-11)
    assert close(LA.expm_action(A, v, t[[0, 1, 3, 8]]), ref[[0, 1, 3, 8]], 1e-11)


# ---------------------------------------------------------------------- Lifetimes
def test_lifetimes_sparse_equals_dense_and_conserves_number(phonon_grid):
    lat, dyn, st, bonds, tr = phonon_grid
    iso = PS.TamuraChannel(dyn, 0.05)
    for chs in ({"iso": iso}, {"iso": iso, "b": PS.BoundaryScattering(30.0)}):
        dense = LT.Lifetimes(st, chs, sparse=False)
        sparse = LT.Lifetimes(st, chs, sparse=True, workers=1)
        assert sp.issparse(sparse.operator()) and not sp.issparse(dense.operator())
        assert close(sparse.operator(), dense.operator(), 1e-12)
        assert close(sparse.conductivity(0.8, "heat"), dense.conductivity(0.8, "heat"))
        assert close(sparse.transport_times(), dense.transport_times())
    # elastic, number conserving: C 1 = 0, and the solution carries no particle number on any block
    C = LT.Lifetimes(st, {"iso": iso}, sparse=True).sparse_operator()
    assert np.max(np.abs(C @ np.ones(st.P))) < 1e-12 * abs(C).max()
    life = LT.Lifetimes(st, {"iso": iso}, sparse=True)
    psi = life.solve(st.v)
    assert len(life._blocks) >= 1
    for idx in life._blocks:
        assert np.all(np.abs(st.m[idx] @ psi[idx]) < 1e-10 * np.abs(st.m[idx, None] * psi[idx]).sum(0))


def test_tamura_rows_parallel_equal_serial(phonon_grid):
    lat, dyn, st, bonds, tr = phonon_grid
    iso = PS.TamuraChannel(dyn, 0.05)
    iso.chunk_rows = 37
    a = iso.sparse_operator(st, workers=1)
    b = iso.sparse_operator(st, workers=4)
    assert (a != b).nnz == 0


def test_electron_phonon_sparse_rows():
    """Inelastic electron-phonon operator on an energy stack: the CSR operator (rows without the stored couplings
    of all pairs) equals the dense one, and ThermalLifetimes gives the same resistivity on both paths."""
    MASS, EF4, C_L = 0.5, 4.0, 0.02
    kF = np.sqrt(2 * MASS * EF4)

    def H(k):
        k = np.atleast_2d(k)
        return (np.sum(k ** 2, axis=1) / (2 * MASS) - EF4)[:, None, None].astype(complex)

    def dH(k, a):
        k = np.atleast_2d(k)
        return (k[:, a] / MASS)[:, None, None].astype(complex)
    T = 2 * C_L * kF
    st = EP.shell_stack(H, np.linspace(-6 * T, 6 * T, 25), 0, n_phi=32, dH=dH, k_max=3 * kF)
    ph = EP.ContinuumPhonons(C_L, None, 1.0)
    ch = EP.ElectronPhononChannel(EP.DeformationPotential(ph, 0.05), T, mode="inelastic")
    assert close(ch.sparse_operator(st, workers=1), ch.operator(st), 1e-12)
    rd = EP.ThermalLifetimes(st, {"ep": ch}, T, sparse=False).conductivity(T)
    rs = EP.ThermalLifetimes(st, {"ep": ch}, T, sparse=True).conductivity(T)
    assert close(rs, rd)


# ---------------------------------------------------------------------- three-phonon
def test_triples_parallel_identical(phonon_grid):
    lat, dyn, st, bonds, tr = phonon_grid
    tr4 = PS.ThreePhononTriples(st, dyn, bonds, workers=4)
    for key in ("a", "b", "c", "A", "umklapp"):
        assert np.array_equal(getattr(tr, key), getattr(tr4, key))


def test_three_phonon_sparse_equals_dense(phonon_grid):
    lat, dyn, st, bonds, tr = phonon_grid
    T = 0.8
    for sym in (False, True):
        assert close(tr.matrix(T, "all", sym, sparse=True), tr.matrix(T, "all", sym), 1e-12)
        assert close(tr.matrix(T, "all", sym, sparse=True, chunk=1000), tr.matrix(T, "all", sym), 1e-12)
    chs = {"normal": PS.ThreePhononChannel(tr, None, "normal", name="normal"),
           "umklapp": PS.ThreePhononChannel(tr, None, "umklapp", name="umklapp"),
           "iso": PS.TamuraChannel(dyn, 0.02), "b": PS.BoundaryScattering(30.0)}
    assert close(PS.symmetric_operator(st, chs, T, sparse=True), PS.symmetric_operator(st, chs, T, sparse=False),
                 1e-12)
    assert close(PS.thermal_conductivity(st, chs, T, sparse=True), PS.thermal_conductivity(st, chs, T, sparse=False))
    for method in ("full", "rta"):
        assert close(PS.collision_matrix(st, chs, T, method, sparse=True), PS.collision_matrix(st, chs, T, method))
    # crystal momentum: normal processes alone conserve it (sparse operator), and kappa is infinite on both paths
    Nn = PS.collision_matrix(st, {"normal": chs["normal"]}, T, "full", sparse=True)
    assert np.linalg.norm(Nn @ st.q) < 1e-8 * spla.norm(Nn) * np.linalg.norm(st.q)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ks = PS.thermal_conductivity(st, {"normal": chs["normal"]}, T, sparse=True)
    assert np.all(np.isinf(np.diag(ks)))


# ---------------------------------------------------------------------- lattice drag
def test_lattice_drag_sparse_equals_dense(phonon_grid):
    lat, dyn, st, bonds, tr = phonon_grid
    chs = {"normal": PS.ThreePhononChannel(tr, None, "normal", name="normal"),
           "umklapp": PS.ThreePhononChannel(tr, None, "umklapp", name="umklapp"), "b": PS.BoundaryScattering(30.0)}
    band = EP.ParabolicBand(0.1, 5.0)
    cp = EP.LatticeDeformationPotential(dyn, 0.5)
    kw = dict(phonon_channels=chs, gamma_e=0.05, window=20.0)
    d = EP.LatticeDrag2D(band, st, cp, 0.8, sparse=False, **kw)
    s = EP.LatticeDrag2D(band, st, cp, 0.8, sparse=True, **kw)
    assert sp.issparse(s.operator()) and close(s.full_operator(), d.full_operator(), 1e-12)
    td, ts = d.transport(), s.transport()
    assert close(ts["L6"], td["L6"])
    for f in ("peltier_drag", "seebeck_drag", "herring"):
        assert np.isclose(getattr(s, f)(), getattr(d, f)(), rtol=RTOL, atol=0)
    assert close(s.phonon_decay_rate(), d.phonon_decay_rate(), 1e-12)
    x = s.drift(0)                                                    # carrier + phonon momentum is conserved
    assert np.linalg.norm(s.operator() @ x) < 1e-10 * spla.norm(s.operator()) * np.linalg.norm(x)


# ---------------------------------------------------------------------- interspecies
def test_interspecies_parallel_identical_and_solvers():
    from qinetic.models.lattice import Lattice
    from qinetic.models.quadratic import build_quadratic
    from qinetic.models import vertices as V
    lat = lambda n: Lattice(np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.zeros((n, 2)))
    mag = build_quadratic(lat(1), onsite=[(0, 0.82)], hoppings=[(0, 0, 1, 0, -0.2), (0, 0, 0, 1, -0.2)],
                          charges={"spin": [-1]}, statistics="bose")
    el = build_quadratic(lat(2), onsite=[(0, -0.025), (1, 0.025)],
                         hoppings=[(o, o, a, b, -1.0) for o in (0, 1) for a, b in ((1, 0), (0, 1))],
                         charges={"charge": [-1, -1], "sz": [0.5, -0.5]}, statistics="fermi", mu=-3.0)
    A, B = IS.Bands(el, 12, shift=0.5, resolve=np.diag([0.5, -0.5])), IS.Bands(mag, 12)
    v = V.sd_exchange(el, mag, 0.05, 1.0)
    c1 = IS.Interspecies(A, B, v, sigma=0.08, adaptive=0.5, chunk=5000, workers=1)
    c4 = IS.Interspecies(A, B, v, sigma=0.08, adaptive=0.5, chunk=5000, workers=4)
    for key in ("ia", "fa", "mb", "W", "dE", "normal"):
        assert np.array_equal(getattr(c1, key), getattr(c4, key))
    ch = {"c": c1.stack(-1.0, None), "h": c1.stack(A.E, B.E)}
    _, Ld = IS.coupled_response(c1, 0.3, 10.0, 10.0, ch, solver="direct")
    _, Lc = IS.coupled_response(c1, 0.3, 10.0, 10.0, ch, solver="cg", tol=1e-13)
    assert close(Lc, Ld)


# ---------------------------------------------------------------------- time-dependent
def test_linear_boltzmann_krylov_equals_eigen(phonon_grid):
    lat, dyn, st, bonds, tr = phonon_grid
    T = 0.8
    chs = {"normal": PS.ThreePhononChannel(tr, None, "normal", name="normal"),
           "umklapp": PS.ThreePhononChannel(tr, None, "umklapp", name="umklapp"), "b": PS.BoundaryScattering(30.0)}
    e = TD.LinearBoltzmann.from_phonons(st, chs, T, mode="eigen")
    k = TD.LinearBoltzmann.from_phonons(st, chs, T, mode="krylov")
    assert k.mode == "krylov" and sp.issparse(k.C)
    b, o = TD.LinearBoltzmann.phonon_heat_vectors(st, T)
    t = np.linspace(0.0, 30.0, 31)
    for drive in ("delta", "step"):
        assert close(k.signal(o[0], b[0], t, drive, t0=1.0), e.signal(o[0], b[0], t, drive, t0=1.0))
        assert close(k.response(b[1], t, drive), e.response(b[1], t, drive))
    phi0 = b[0] / np.maximum(st.m, 1e-300)
    assert close(k.propagate(phi0, t), e.propagate(phi0, t))
    assert close(k.ac(o[0], b[0], [0.0, 0.3, 2.0]), e.ac(o[0], b[0], [0.0, 0.3, 2.0]))
    assert np.isclose(k.dc(o[0], b[0]), PS.thermal_conductivity(st, chs, T)[0, 0], rtol=RTOL)
    assert close(k.entropy_production(phi0), e.entropy_production(phi0))
    assert np.array_equal(k.rates, e.rates) or close(k.rates, e.rates, 1e-12)    # the spectrum on demand
