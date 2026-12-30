"""Matrix-free real-time kinetics (time_dependent.LinearBoltzmann(..., mode='matrix_free')): the exponential actions
(free relaxation, delta and step drives), chi(omega) and the DC limit with C only applied equal the stored sparse path
(mode 'krylov') and the eigen-decomposition; the structured Callaway operator (phonon_scattering.CallawayOperator)
equals the dense collision_matrix."""
import numpy as np
import pytest
import scipy.sparse as sp

from qinetic.engines import impurity as IM
from qinetic.engines import lifetimes as LT
from qinetic.engines import matrix_free as MF
from qinetic.engines import phonon_scattering as PS
from qinetic.engines import time_dependent as TD
from qinetic.inputs import config as C
from qinetic.models.lattice import preset
from qinetic.models.phonons import build_phonons, spring_block


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def _problem(P=40, n0=0, seed=5):
    rng = np.random.default_rng(seed)
    X = sp.random(P, 3 * P, density=0.08, random_state=seed).toarray()
    Cm = X @ X.T + (np.diag(rng.uniform(0.2, 1.0, P)) if n0 == 0 else 0.0)
    W = rng.uniform(0.5, 2.0, P)
    return sp.csr_matrix(Cm), W, rng


def _form(Csp):
    return MF.OperatorForm(lambda X: Csp @ X, Csp.diagonal())


def test_operator_form_basics():
    Csp, W, rng = _problem()
    F = _form(Csp)
    X = rng.normal(size=(Csp.shape[0], 3))
    assert rel(F @ X, Csp @ X) < 1e-15 and rel(F.toarray(), Csp.toarray()) < 1e-15
    idx = np.arange(0, Csp.shape[0], 2)
    assert rel(F.submatrix(idx).toarray(), Csp.toarray()[np.ix_(idx, idx)]) < 1e-15
    s = rng.uniform(1, 2, Csp.shape[0])
    assert rel(F.scaled(s, 1 / s).toarray(), (s[:, None] * Csp.toarray() / s[None, :])) < 1e-14
    assert F.trace() == pytest.approx(Csp.diagonal().sum(), rel=1e-15)


def test_matrix_free_equals_krylov_and_eigen():
    Csp, W, rng = _problem()
    P = len(W)
    kry = TD.LinearBoltzmann(Csp, W, mode="krylov")
    mf = TD.LinearBoltzmann(_form(Csp), W, mode="matrix_free")
    eig = TD.LinearBoltzmann(Csp.toarray(), W, mode="eigen")
    assert mf.mode == "matrix_free" and TD.LinearBoltzmann(_form(Csp), W).mode == "matrix_free"
    phi0, b, o = rng.normal(size=P), rng.normal(size=P), rng.normal(size=P)
    t = np.linspace(0.0, 3.0, 31)
    for tt in (t, np.array([0.0, 0.3, 1.7, 2.0])):                   # uniform grid and single times
        assert rel(mf.propagate(phi0, tt), kry.propagate(phi0, tt)) < 1e-11
    assert rel(mf.propagate(phi0, t), eig.propagate(phi0, t)) < 1e-10
    for drive in ("delta", "step"):
        assert rel(mf.response(b, t, drive, t0=0.5), kry.response(b, t, drive, t0=0.5)) < 1e-11
        assert rel(mf.signal(o, b, t, drive), eig.signal(o, b, t, drive)) < 1e-10
    om = np.array([0.0, 0.1, 1.0, 5.0])
    assert rel(mf.ac(o, b, om), kry.ac(o, b, om)) < 1e-10
    assert rel(mf.ac(o, b, om), eig.ac(o, b, om)) < 1e-10
    assert mf.dc(o, b) == pytest.approx(eig.dc(o, b), rel=1e-11)
    x = rng.normal(size=(2, P))
    assert rel(mf.entropy_production(x), eig.entropy_production(x)) < 1e-12
    assert mf.relaxation_rate(phi0) == pytest.approx(eig.relaxation_rate(phi0), rel=1e-12)
    assert rel(mf.rates, eig.rates) < 1e-10                       # the spectrum on demand
    phi = mf.integrate(b, np.linspace(0, 1, 5), lambda s: np.exp(-s))
    assert rel(phi, eig.integrate(b, np.linspace(0, 1, 5), lambda s: np.exp(-s))) < 1e-8


def test_matrix_free_zero_mode_dc_is_infinite():
    rng = np.random.default_rng(2)
    P = 20
    X = rng.normal(size=(P, P - 1))
    Cm = X @ X.T                                                  # one zero mode
    W = rng.uniform(0.5, 2.0, P)
    z = np.linalg.eigh(Cm)[1][:, 0]
    mf = TD.LinearBoltzmann(_form(sp.csr_matrix(Cm)), W, mode="matrix_free")
    assert mf.dc(z, z) == np.inf
    assert mf.is_conserved(z / W * W)


@pytest.fixture(scope="module")
def afm_life():
    cfg = {"model": {"name": "Neel AFM", "S": 1.0},
           "lattice": {"a1": [1.7320508075688772, 0.0], "a2": [0.8660254037844386, 1.5],
                       "sites": [[0.0, 0.0], [0.0, -1.0]], "names": ["A", "B"], "spins": [1, -1]},
           "interaction": [{"type": "heisenberg", "J": 1.0, "shell": 1}, {"type": "dmi", "D": 0.3, "shell": 2}],
           "anisotropy": {"K": -0.1}, "field": {"Bz": 0.0}}
    model = C.model_from_config(cfg)
    st = LT.grid_states(model, 14, (0.0, np.inf), 0.3)
    T = 0.7
    chs = {f"imp{i}": c for i, c in enumerate(IM.site_impurities(model, 0.02, 0.5))}
    chs.update(gilbert=LT.GilbertDamping(0.01), normal=LT.NormalProcesses(0.5, T))
    return LT.Lifetimes(st, chs, T=T, workers=1), T


def test_lifetimes_matrix_free_equals_sparse(afm_life):
    life, T = afm_life
    kry = TD.LinearBoltzmann.from_lifetimes(life, mode="krylov")
    mf = TD.LinearBoltzmann.from_lifetimes(life, mode="matrix_free")
    b, o = TD.LinearBoltzmann.lifetimes_vectors(life, "heat", T)
    t = np.linspace(0.0, 20.0, 41)
    assert rel(mf.signal(o[0], b[0], t, "delta"), kry.signal(o[0], b[0], t, "delta")) < 1e-10
    assert rel(mf.propagate(b[0], t), kry.propagate(b[0], t)) < 1e-10
    assert mf.dc(o[0], b[0]) == pytest.approx(kry.dc(o[0], b[0]), rel=1e-10)
    assert rel(mf.ac(o[0], b[0], [0.05, 0.5]), kry.ac(o[0], b[0], [0.05, 0.5])) < 1e-9


@pytest.fixture(scope="module")
def phonons():
    lat = preset("square")
    blocks = [(i, j, a, b, spring_block(d, kL=2.0)) for (i, j, a, b, d) in lat.shell(1)] + \
             [(i, j, a, b, spring_block(d, kL=1.0)) for (i, j, a, b, d) in lat.shell(2)]
    dyn = PS.Dynamics(build_phonons(lat, [1.0], blocks, directions="xy"))
    st = PS.grid_states(dyn, 11, sigma=0.25)
    tr = PS.ThreePhononTriples(st, dyn, PS.cubic_bonds(lat, {1: 6.0, 2: 3.0}), workers=1)
    chs = {"normal": PS.ThreePhononChannel(tr, None, "normal", name="normal"),
           "umklapp": PS.ThreePhononChannel(tr, None, "umklapp", name="umklapp"),
           "b": PS.BoundaryScattering(30.0)}
    return st, chs


def test_callaway_structured_equals_dense(phonons):
    st, chs = phonons
    T = 0.8
    dense = PS.collision_matrix(st, chs, T, "callaway")
    op = PS.collision_matrix(st, chs, T, "callaway", structured=True)
    assert np.array_equal(op.toarray(), dense)                     # same factors, same arithmetic
    X = np.random.default_rng(0).normal(size=(st.P, 4))
    assert rel(op @ X, dense @ X) < 1e-12
    assert rel(op.diagonal(), np.diag(dense)) < 1e-12
    q = getattr(st, "q", st.k)
    GR = sum(np.asarray(c.rates(st), float) for n, c in PS._at(chs, T).items() if n != "normal")
    w = T * LT.minus_df0("bose", st.E, T)
    assert rel(op @ q, (st.m * w * GR)[:, None] * q) < 1e-12        # normal processes conserve crystal momentum
    rta = PS.collision_matrix(st, chs, T, "rta", structured=True)
    assert np.array_equal(rta.toarray(), PS.collision_matrix(st, chs, T, "rta"))


def test_callaway_matrix_free_kinetics(phonons):
    st, chs = phonons
    T = 0.8
    eig = TD.LinearBoltzmann.from_phonons(st, chs, T, "callaway", mode="eigen")
    mf = TD.LinearBoltzmann.from_phonons(st, chs, T, "callaway", mode="matrix_free")
    b, o = TD.LinearBoltzmann.phonon_heat_vectors(st, T)
    kap = PS.thermal_conductivity(st, chs, T, "callaway")
    assert mf.dc(o[0], b[0]) == pytest.approx(eig.dc(o[0], b[0]), rel=1e-10)
    assert mf.dc(o[0], b[0]) == pytest.approx(kap[0, 0], rel=1e-9)
    t = np.linspace(0.0, 10.0, 21)
    assert rel(mf.signal(o[0], b[0], t), eig.signal(o[0], b[0], t)) < 1e-10
