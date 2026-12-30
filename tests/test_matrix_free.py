"""Matrix-free collision operators (engines/matrix_free.py): C x and the symmetric form recomputed block by block
equal the stored (dense or CSR) operators, and the Lifetimes / phonon solves equal the sparse path to 1e-12, with the
conservation blocks (phonon number under elastic isotope scattering) found the same way; the
parallel products equal the serial ones."""
import numpy as np
import pytest

from qinetic.engines import impurity as IM
from qinetic.engines import lifetimes as LT
from qinetic.engines import matrix_free as MF
from qinetic.engines import phonon_scattering as PS
from qinetic.inputs import config as C
from qinetic.models.lattice import preset
from qinetic.models.phonons import build_phonons, spring_block

TOL = 1e-12


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def _afm():
    """Neel antiferromagnet on the honeycomb lattice (tutorial 47; reduced (a, b^dag) basis)."""
    cfg = {"model": {"name": "Neel AFM", "S": 1.0},
           "lattice": {"a1": [1.7320508075688772, 0.0], "a2": [0.8660254037844386, 1.5],
                       "sites": [[0.0, 0.0], [0.0, -1.0]], "names": ["A", "B"], "spins": [1, -1]},
           "interaction": [{"type": "heisenberg", "J": 1.0, "shell": 1}, {"type": "dmi", "D": 0.3, "shell": 2}],
           "anisotropy": {"K": -0.1}, "field": {"Bz": 0.0}}
    return C.model_from_config(cfg)


@pytest.fixture(scope="module")
def afm_states():
    model = _afm()
    return model, LT.grid_states(model, 14, (0.0, np.inf), 0.3)


def test_hermitian_factors():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(7, 3)) + 1j * rng.normal(size=(7, 3))
    b = rng.normal(size=(9, 3)) + 1j * rng.normal(size=(9, 3))
    L, R = MF.hermitian_factors(a, b)
    assert L.shape == (7, 9) and R.shape == (9, 9)
    assert rel(L @ R.T, np.abs(a @ b.T) ** 2) < 1e-14


def test_impurity_factors_equal_pair_rates(afm_states):
    model, st = afm_states
    for ch in IM.site_impurities(model, 0.02, 0.5) + [IM.continuum_white_noise(0.01, 2)]:
        L, R = ch.factors(st)
        assert rel(st.kernel() * (L @ R.T), ch.pair_rates(st)) < TOL


def test_operator_products_equal_stored(afm_states):
    model, st = afm_states
    T = 0.7
    chs = {f"imp{i}": c for i, c in enumerate(IM.site_impurities(model, 0.02, 0.5))}
    chs.update(gilbert=LT.GilbertDamping(0.01), normal=LT.NormalProcesses(0.5, T))
    C_dense = LT.Lifetimes(st, chs, sparse=False).operator()
    op = MF.CollisionOperator(st, list(chs.values()), workers=1, block_entries=3000)
    X = np.random.default_rng(2).normal(size=(st.P, 3))
    assert rel(op.apply(X), C_dense @ X) < TOL
    assert rel(op.apply(X, transpose=True), C_dense.T @ X) < TOL
    assert rel(op.diagonal(), np.diag(C_dense)) < TOL
    s = st.m * st.weights(T)
    Sd = s[:, None] * C_dense
    assert rel(op.symmetric_apply(X, s), 0.5 * (Sd + Sd.T) @ X) < TOL


@pytest.mark.parametrize("with_gilbert", [True, False])
def test_lifetimes_matrix_free_equals_sparse(afm_states, with_gilbert):
    """Impurities (+ Gilbert): conductivity, transport times and conservation blocks against the sparse path (the
    Bogoliubov impurity vertex has anomalous terms: no number-conserving block in either path)."""
    model, st = afm_states
    T = 0.7
    chs = {f"imp{i}": c for i, c in enumerate(IM.site_impurities(model, 0.02, 0.5))}
    if with_gilbert:
        chs["gilbert"] = LT.GilbertDamping(0.01)
    ref = LT.Lifetimes(st, chs, T=T, sparse=True, workers=1)
    mf = LT.Lifetimes(st, chs, T=T, matrix_free=True, workers=1, block_entries=5000)
    assert rel(mf.conductivity(T, "heat"), ref.conductivity(T, "heat")) < TOL
    assert rel(mf.transport_times(), ref.transport_times()) < TOL
    assert sorted(map(tuple, mf._blocks)) == sorted(map(tuple, ref._blocks))


def test_normal_processes_matrix_free(afm_states):
    """Callaway normal processes (rank-2 projector) with impurities and Gilbert damping, symmetric form at T, and the
    non-symmetric (GMRES) path without T, against the dense solve."""
    model, st = afm_states
    T = 0.6
    chs = {f"imp{i}": c for i, c in enumerate(IM.site_impurities(model, 0.02, 0.5))}
    chs.update(gilbert=LT.GilbertDamping(0.01), normal=LT.NormalProcesses(0.5, T))
    ref = LT.Lifetimes(st, chs, T=T, sparse=False).conductivity(T, "heat")
    mf = LT.Lifetimes(st, chs, T=T, matrix_free=True, workers=1).conductivity(T, "heat")
    assert rel(mf, ref) < 1e-11
    ref = LT.Lifetimes(st, chs, sparse=False).transport_times()
    mf = LT.Lifetimes(st, chs, matrix_free=True, workers=1, solver_rtol=1e-14).transport_times()
    assert rel(mf, ref) < 1e-10


def test_parallel_products_identical(afm_states):
    model, st = afm_states
    chs = IM.site_impurities(model, 0.02, 0.5) + [LT.GilbertDamping(0.01)]
    X = np.random.default_rng(3).normal(size=(st.P, 2))
    a = MF.CollisionOperator(st, chs, workers=1, block_entries=4000)
    b = MF.CollisionOperator(st, chs, workers=4, block_entries=4000)
    assert np.array_equal(a.apply(X), b.apply(X))
    assert np.array_equal(a.pairs.rates, b.pairs.rates) and np.array_equal(a.pairs.labels, b.pairs.labels)


def test_shell_states_matrix_free():
    """Energy-shell states (kernel 1): W V = L (R^T V) exactly; the Dirac Born conductivity of both paths."""
    H, dH = IM.dirac_hamiltonian(1.0, 0.4)
    st = IM.shell(H, 0.9, 1, n_phi=64, dH=dH, k_max=10.0)
    ch = {"imp": IM.continuum_white_noise(0.05, 2)}
    ref = LT.Lifetimes(st, ch, sparse=False).conductivity()
    mf = LT.Lifetimes(st, ch, matrix_free=True, workers=1).conductivity()
    assert rel(mf, ref) < TOL


@pytest.fixture(scope="module")
def phonons():
    lat = preset("square")
    blocks = [(i, j, a, b, spring_block(d, kL=2.0)) for (i, j, a, b, d) in lat.shell(1)] + \
             [(i, j, a, b, spring_block(d, kL=1.0)) for (i, j, a, b, d) in lat.shell(2)]
    dyn = PS.Dynamics(build_phonons(lat, [1.0], blocks, directions="xy"))
    st = PS.grid_states(dyn, 11, sigma=0.25)
    tr = PS.ThreePhononTriples(st, dyn, PS.cubic_bonds(lat, {1: 6.0, 2: 3.0}), workers=1)
    return dyn, st, tr


def test_phonon_matrix_free_equals_sparse(phonons):
    dyn, st, tr = phonons
    T = 0.8
    iso = PS.TamuraChannel(dyn, 0.02)
    assert rel(st.kernel() * (lambda f: f[0] @ f[1].T)(iso.factors(st)), iso.pair_rates(st)) < TOL
    chs = {"normal": PS.ThreePhononChannel(tr, None, "normal", name="normal"),
           "umklapp": PS.ThreePhononChannel(tr, None, "umklapp", name="umklapp"),
           "iso": iso, "b": PS.BoundaryScattering(30.0)}
    ref = PS.thermal_conductivity(st, chs, T, sparse=True)
    mf = PS.thermal_conductivity(st, chs, T, matrix_free=True, workers=1)
    assert rel(mf, ref) < TOL
    # three-phonon entries applied from the triples equal the stored operator
    ch = chs["umklapp"].at(T)
    X = np.random.default_rng(5).normal(size=(st.P, 2))
    en = MF.triples_entries(ch, chunk=500, workers=1)
    assert rel(en.apply(X), ch.operator(st) @ X) < TOL
    assert rel(en.apply(X, transpose=True), ch.operator(st).T @ X) < TOL


def test_number_conserving_blocks_matrix_free(phonons):
    """Elastic isotope scattering conserves the phonon number on every energy-connected block: the matrix-free path
    finds the same blocks, projects the right-hand side and gauges the solution like the sparse path."""
    dyn, st, tr = phonons
    chs = {"iso": PS.TamuraChannel(dyn, 0.05)}
    ref = LT.Lifetimes(st, chs, sparse=True, workers=1)
    mf = LT.Lifetimes(st, chs, matrix_free=True, workers=1, block_entries=3000)
    a, b = mf.solve(st.v), ref.solve(st.v)
    assert len(ref._blocks) >= 1
    assert sorted(map(tuple, mf._blocks)) == sorted(map(tuple, ref._blocks))
    assert rel(a, b) < TOL
    assert rel(mf.conductivity(0.8, "heat"), ref.conductivity(0.8, "heat")) < TOL


def test_auto_switch(afm_states, monkeypatch):
    model, st = afm_states
    chs = {"imp": IM.site_impurities(model, 0.02, 0.5)[0]}
    life = LT.Lifetimes(st, chs, sparse=True)
    assert not life._use_matrix_free()
    monkeypatch.setattr(MF, "MATRIX_FREE_BYTES", 1.0)
    assert life._use_matrix_free()
    assert MF.estimate_csr_bytes(st) <= 12.0 * st.P ** 2


def test_channel_rates_by_row_blocks(afm_states, monkeypatch):
    """Channel.rates from row blocks (large grids) equals pair_rates @ m for channels with exact rows (impurities)."""
    model, st = afm_states
    ch = IM.site_impurities(model, 0.02, 0.5)[0]
    ref = ch.pair_rates(st) @ st.m
    monkeypatch.setattr(LT.LA, "want_sparse", lambda P: True)
    ch.chunk_rows = 53
    assert rel(ch.rates(st), ref) < TOL
