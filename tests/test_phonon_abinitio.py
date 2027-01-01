"""Ab initio phonon transport (inputs.phonopy.AnharmonicCrystal, engines.phonon_abinitio) on a self-made fixture:
a two-atom CsCl-type crystal with central pair potentials (analytic second and third derivatives, exact sum rules
and permutation symmetry), no first-principles data."""
import itertools
import os

import numpy as np
import pytest

from qinetic.inputs import phonopy as PH
from qinetic.engines import phonon_abinitio as AI

A = 3.0 * np.eye(3)
FRAC = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
MASSES = np.array([20.0, 30.0])
D1 = 3.0 * np.sqrt(3) / 2
SHELLS = [(D1, 0.05, 5.0, -30.0), (3.0, 0.02, 1.5, -8.0)]       # (r, phi', phi'', phi''') eV/A^n


@pytest.fixture(scope="module")
def crystal():
    return PH.pair_potential_crystal(A, FRAC, MASSES, (3, 3, 3), SHELLS, name="CsCl toy")


@pytest.fixture(scope="module")
def bte(crystal):
    return AI.PhononBTE(crystal, 4, isotopes=[1e-3, 2e-3], boundary=1e-6, workers=1)


def test_pair_potential_sum_rules_and_symmetry():
    _, _, fc2, fc3 = PH.pair_potential_force_constants(A, FRAC, (3, 3, 3), SHELLS)
    assert np.max(np.abs(fc2.sum(axis=1))) < 1e-12
    assert np.max(np.abs(fc3.sum(axis=2))) < 1e-12
    assert np.allclose(fc2, np.transpose(fc2, (1, 0, 3, 2)))
    for p in itertools.permutations(range(3)):
        assert np.allclose(fc3, np.transpose(fc3, p + tuple(3 + x for x in p)), atol=1e-12)


def test_dynamical_matrix_gauge_and_stability(crystal):
    rng = np.random.default_rng(1)
    q = rng.normal(size=(5, 3))
    D = crystal.dynamical_matrix(q)
    assert np.allclose(D, np.conj(np.swapaxes(D, -1, -2)))
    assert np.allclose(crystal.dynamical_matrix(-q), np.conj(D))                     # e(-q) = e(q)^*
    assert np.allclose(crystal.dynamical_matrix(q + crystal.recip[1]), D)            # lattice gauge: periodic
    nu0 = crystal.frequencies_THz(np.zeros((1, 3)))[0]
    assert np.max(np.abs(nu0[:3])) < 1e-6 and np.min(nu0[3:]) > 1.0
    k = AI.MPGrid(6).k @ crystal.recip
    assert np.min(crystal.frequencies_THz(k)[1:]) > 0                              # stable away from Gamma


def test_frequencies_match_position_gauge_table(crystal):
    """Same frequencies as inputs.phonopy.PhononTable (position gauge, bond blocks of the same fc2)."""
    SL, sfrac, fc2, _ = PH.pair_potential_force_constants(A, FRAC, (3, 3, 3), SHELLS)
    _, _, smap = PH.supercell(A, FRAC, (3, 3, 3))
    rows = [smap.index((j, (0, 0, 0))) for j in range(2)]
    st = dict(unit=(A, FRAC, ["A", "B"], MASSES), supercell=(SL, sfrac, ["A"] * len(sfrac), np.ones(len(sfrac))),
              supercell_matrix=np.diag([3.0, 3.0, 3.0]))
    blocks = PH.bond_blocks(st, fc2[rows], rows)
    tab = PH.PhononTable(A, FRAC @ A, MASSES, blocks)
    q = np.random.default_rng(2).normal(size=(6, 3))
    assert np.allclose(tab.frequencies(q) * PH.TO_THZ, crystal.frequencies_THz(q), atol=1e-9)


def test_group_velocity_finite_difference(crystal):
    q = np.array([[0.31, 0.17, 0.05]])
    om, _, v = crystal.modes(q)
    h = 1e-5
    for c in range(3):
        dq = np.zeros((1, 3)); dq[0, c] = h
        fd = (crystal.modes(q + dq)[0] - crystal.modes(q - dq)[0]) / (2 * h) * 1e-10      # (rad/s) A -> m/s
        assert np.allclose(v[0, :, c], fd[0], rtol=1e-5, atol=1e-3)


def test_grid_pairs_time_reversal(bte):
    g = bte.grid
    assert np.allclose(bte.omega[g.neg], bte.omega)
    assert np.allclose(bte.v[g.neg], -bte.v)
    assert np.allclose(bte.e[g.neg], np.conj(bte.e))                     # incl. real vectors where -q = q + G
    self_conj = g.neg == np.arange(g.n)
    assert np.sum(self_conj) == 8 and np.allclose(bte.e[self_conj].imag, 0)


def test_vertex_permutation_symmetry(bte):
    """|V(1, 2, 3)|^2 does not depend on which mode is the row (lattice-gauge vertex, inputs.phonopy)."""
    g = bte.grid
    a, b = 5, 22
    c = int(g.index(-g.m[a] - g.m[b]))
    V = bte._vertex(a, np.array([b]), np.array([c]))[0]
    Vb = bte._vertex(b, np.array([a]), np.array([c]))[0]                   # row b, partner a
    Vc = bte._vertex(c, np.array([a]), np.array([b]))[0]                   # row c, partner a, third b
    assert np.allclose(np.transpose(Vb, (1, 0, 2)), V, rtol=1e-10, atol=1e-12 * V.max())
    assert np.allclose(np.transpose(Vc, (1, 2, 0)), V, rtol=1e-10, atol=1e-12 * V.max())


def test_collision_matrix_symmetric_psd_and_diagonal(bte):
    T = 300.0
    cm = bte.collision_matrix(T)
    Om = cm["Omega"]
    assert cm["asymmetry"] < 1e-10
    lam = np.linalg.eigvalsh(Om)
    assert lam.min() > -1e-9 * lam.max()
    x, nn = bte._drive(T)
    ok = bte.valid.ravel()
    # diag(Omega) / n0(n0+1) is the golden-rule rate except for the processes in which the mode meets itself
    # (l + l -> l'', l -> l' + l'; weight 1/N), counted with their stoichiometry in Omega
    rel = np.abs(np.diag(Om)[ok] / nn.ravel()[ok] / cm["rates"]["total"].ravel()[ok] - 1)
    assert np.median(rel) < 1e-10 and rel.max() < 0.05
    r = bte.rates(T, symmetry=False)["total"]
    assert np.allclose(r[bte.valid], np.array([bte._degenerate_average(a, cm["rates"]["total"][a])
                                               for a in range(bte.N)])[bte.valid], rtol=1e-10)


def test_symmetry_reduction_equals_full_grid(crystal, bte):
    assert len(AI.point_group(crystal)) == 48
    # fixed Gaussian: the rates are invariant under the point group, the star copies are exact.  (The
    # normal/umklapp label of processes with zone-boundary momenta depends on the Wigner-Seitz folding: compare the
    # sum.)
    bf = AI.PhononBTE(crystal, 4, isotopes=[1e-3, 2e-3], sigma=0.5)
    r1, r0 = bf.rates(300.0, symmetry=True), bf.rates(300.0, symmetry=False)
    assert r1["n_irreducible"] < bf.N
    for k in ("total", "isotope"):
        assert np.allclose(r1[k], r0[k], rtol=1e-8, atol=1e-8 * r0["total"].max())
    # adaptive widths and |v| / L use the velocities of single modes, which inside a degenerate multiplet depend on
    # the basis: equal up to that ambiguity
    r1, r0 = bte.rates(300.0, symmetry=True), bte.rates(300.0, symmetry=False)
    ok = r0["total"] > 0
    dev = np.max(np.abs(r1["total"][ok] / r0["total"][ok] - 1))
    print("adaptive: max relative difference star copy / direct", dev)
    assert dev < 2e-2


def test_refine_gamma(crystal):
    # one sub-point per cell is the grid itself: the off-grid kernel reproduces the grid rates (fixed Gaussian,
    # boundary with |v|: the self-conjugate point Gamma has v = 0 on both)
    b = AI.PhononBTE(crystal, 4, isotopes=[1e-3, 2e-3], boundary=1e-6, sigma=0.5, workers=1)
    T = 300.0
    st = b.refine_gamma(T, 1, 1)
    r = b.rates(T)
    o = np.concatenate([np.setdiff1d(np.arange(b.N), st["replaced"]), st["replaced"]])
    assert np.allclose(st["rates"]["total"], r["total"][o], rtol=1e-8, atol=1e-8 * r["total"].max())
    assert np.allclose(b.kappa_rta(T, refine=(1, 1)), b.kappa_rta(T), rtol=1e-8)
    # a finer mesh in the cells of Gamma and its neighbours: weights sum to one, the same result for 1 and 2 workers
    s3 = b.refine_gamma(T, 3, 1)
    assert np.isclose(s3["weight"].sum(), 1.0)
    assert s3["n_irreducible"] < s3["n_fine"]
    b2 = AI.PhononBTE(crystal, 4, isotopes=[1e-3, 2e-3], boundary=1e-6, sigma=0.5, workers=2)
    assert np.array_equal(b2.refine_gamma(T, 3, 1)["rates"]["total"], s3["rates"]["total"])
    k3 = b.kappa_rta(T, refine=(3, 1))
    assert np.all(np.isfinite(k3)) and k3[0, 0] > 0
    t = b.ttg(T, [1e-7, 1e-5], refine=(3, 1))
    assert np.all(np.isfinite(t["kappa_eff"]))


def test_workers_identical(crystal):
    b1 = AI.PhononBTE(crystal, 3, isotopes=1e-3, workers=1)
    b4 = AI.PhononBTE(crystal, 3, isotopes=1e-3, workers=4)
    r1, r4 = b1.rates(200.0), b4.rates(200.0)
    assert np.array_equal(r1["total"], r4["total"])
    assert np.array_equal(b1.collision_matrix(200.0)["Omega"], b4.collision_matrix(200.0)["Omega"])


def test_kappa_rta_full_consistency(bte):
    T = 300.0
    Om = bte.collision_matrix(T)["Omega"]
    x, nn = bte._drive(T)
    rt = np.where(bte.valid, np.diag(Om).reshape(bte.N, bte.nb) / np.where(bte.valid, nn, 1.0), 0.0)
    c = bte.heat_capacity_modes(T)
    tau = np.where(bte.valid, 1.0 / np.where(bte.valid, rt, 1.0), 0.0)
    # the full solver works with the velocity vectors of one basis (degenerate multiplets rotated along a fixed
    # direction), so its diagonal limit is the RTA sum of v_a v_b in that basis
    k_rta = bte.symmetrize(np.einsum("qs,qsa,qsb->ab", c * tau, bte.v, bte.v) / (bte.N * bte.volume))
    k_diag, _ = bte.kappa_full(T, Omega=np.diag(np.diag(Om)))
    assert np.allclose(k_diag, k_rta, rtol=1e-8, atol=1e-10 * k_rta[0, 0])
    k_full, info = bte.kappa_full(T)
    assert max(info["residual"]) < 1e-8
    assert np.allclose(np.diag(k_full), k_full[0, 0], rtol=1e-6)                 # cubic
    assert k_full[0, 0] > 0


def test_accumulation_and_heat_capacity(bte):
    lam, acc = bte.accumulation(300.0)
    assert np.isclose(acc[-1], np.trace(bte.kappa_rta(300.0)) / 3, rtol=1e-10)
    assert np.all(np.diff(lam) >= 0)
    # Dulong-Petit at high T: 3 n k_B per cell
    C = bte.heat_capacity(1e5) * bte.volume
    assert np.isclose(C, 6 * AI.KB * np.sum(bte.valid) / bte.valid.size, rtol=1e-3)


def test_ttg_closed_form_equals_spacetime_solver(bte):
    T = 300.0
    L = np.array([3e-8, 1e-7, 1e-6])
    pg = bte.phonon_grating(T, kind="rta", membrane=2e-8)
    k_solver, _ = pg.kappa_eff(L)
    k_closed = bte.ttg(T, L, membrane=2e-8)["kappa_eff"]
    assert np.allclose(k_closed, k_solver, rtol=1e-7)
    tt = bte.ttg(T, [1.0])
    assert np.isclose(tt["kappa_eff"][0], tt["kappa_rta"], rtol=1e-6)
    # Johnson's estimate has the q -> 0 limit trace(kappa)/3, kappa_eff the unsymmetrized sum of v_x^2: they differ
    # by the anisotropy the velocity basis of degenerate multiplets leaves on the coarse 4^3 grid
    assert np.isclose(tt["kappa_johnson"][0], np.trace(bte.kappa_rta(T)) / 3, rtol=1e-8)
    assert np.isclose(tt["kappa_johnson"][0], tt["kappa_eff"][0], rtol=3e-2)


def test_ttg_full_operator_long_period(bte):
    T = 300.0
    pg = bte.phonon_grating(T, kind="full", conserve_energy=True)
    k, _ = pg.kappa_eff([1e-3])
    kf, _ = bte.kappa_full(T)
    assert abs(pg.extra["energy_violation"]) < 0.05
    assert np.isclose(k[0], kf[0, 0], rtol=0.05)


def test_isotope_g_natural_silicon():
    assert np.isclose(PH.isotope_g(PH.SILICON_ISOTOPES), 2.007e-4, rtol=2e-3)


def test_save_load_roundtrip(tmp_path, crystal):
    p = os.path.join(tmp_path, "toy.npz")
    crystal.save(p)
    c2 = PH.AnharmonicCrystal.load(p)
    q = np.random.default_rng(3).normal(size=(3, 3))
    assert np.allclose(c2.frequencies_THz(q), crystal.frequencies_THz(q))
    assert np.array_equal(c2.fc3, crystal.fc3)


def test_phono3py_files_roundtrip(tmp_path):
    pytest.importorskip("h5py")
    SL, sfrac, fc2, fc3 = PH.pair_potential_force_constants(A, FRAC, (3, 3, 3), SHELLS)
    _, _, smap = PH.supercell(A, FRAC, (3, 3, 3))
    rows = [smap.index((j, (0, 0, 0))) for j in range(2)]
    PH.write_fc_hdf5(os.path.join(tmp_path, "fc3.hdf5"), fc3[rows], rows, "fc3")
    PH.write_fc_hdf5(os.path.join(tmp_path, "fc2.hdf5"), fc2, None, "fc2")          # full fc2
    PH.write_structure(os.path.join(tmp_path, "unit.yaml"), A, FRAC, ["A", "B"], MASSES, np.diag([3, 3, 3]), SL,
                       sfrac, ["A"] * 27 + ["B"] * 27, [MASSES[0]] * 27 + [MASSES[1]] * 27)
    txt = open(os.path.join(tmp_path, "unit.yaml")).read()
    prim = txt[txt.index("unit_cell:"):txt.index("supercell:")].replace("unit_cell:", "primitive_cell:")
    with open(os.path.join(tmp_path, "phono3py_disp.yaml"), "w") as f:
        f.write(txt + "\n" + prim)
    cr = PH.load_phono3py(os.path.join(tmp_path, "phono3py_disp.yaml"))
    ref = PH.pair_potential_crystal(A, FRAC, MASSES, (3, 3, 3), SHELLS)
    q = np.random.default_rng(4).normal(size=(4, 3))
    assert np.allclose(cr.frequencies_THz(q), ref.frequencies_THz(q), atol=1e-9)
    b1, b2 = AI.PhononBTE(cr, 3), AI.PhononBTE(ref, 3)
    assert np.allclose(b1.rates(300.0)["total"], b2.rates(300.0)["total"], rtol=1e-9)
