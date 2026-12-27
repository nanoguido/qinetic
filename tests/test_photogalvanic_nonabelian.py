"""Non-Abelian (degenerate-band) shift and injection currents (engines.photogalvanic) on a PT-symmetric honeycomb
antiferromagnet with Kramers pairs at every k (Watanabe and Yanase, PRX 11, 011001 (2021); Ahn, Guo and Nagaosa,
PRX 10, 041041 (2020)):
  * the sum rule for the covariant derivative against finite differences with the multiplets parallel-transported
    by the discrete Wilson line (polar decomposition of the overlaps);
  * gauge invariance of the multiplet-summed integrands under random U(2) rotations (single band pairs are not);
  * the Abelian recipe (per-band U(1) transport) fails: in a smooth k-dependent U(2) gauge it changes the circular
    shift integrand linearly with the gauge twist, and with tol = 0 (degenerate partners treated as distinct bands)
    the circular shift current changes by an order of magnitude;
  * s_z-conserving limit: the 4-band result equals the sum of the two 2-band (Abelian) spin sectors;
  * symmetry selection rules: PT kills the linear shift and the circular injection current, T kills the circular
    shift (gyration) current and the linear injection current;
  * lifting the degeneracy by a PT-breaking stagger eps: with eps below the degeneracy threshold tol the degenerate
    result is recovered to O(eps^2); the linear shift current grows as eps and the injection current is continuous."""
import numpy as np
import pytest

from qinetic.engines import photogalvanic as PG

NEEL = (np.sin(0.7) * np.cos(0.4), np.sin(0.7) * np.sin(0.4), np.cos(0.7))   # tilted: s_z not conserved
W = np.array([1.5, 2.0, 2.5, 3.0])


@pytest.fixture(scope="module")
def pt_model():
    return PG.honeycomb_neel_table(neel=NEEL)


def _k(n=8, seed=1):
    return np.random.default_rng(seed).uniform(-3, 3, size=(n, 2))


def test_kramers_pairs(pt_model):
    e = np.linalg.eigvalsh(pt_model.H(_k(50)))
    assert np.max(np.abs(e[:, 1] - e[:, 0])) < 1e-12 and np.max(np.abs(e[:, 3] - e[:, 2])) < 1e-12
    assert np.min(e[:, 2] - e[:, 1]) > 0.5
    same = PG.multiplets(e)
    assert same.shape == (50, 4, 4) and np.all(same[:, 0, 1]) and not np.any(same[:, 1, 2])


def test_wilson_line_finite_differences(pt_model):
    k0 = _k(1)[0]
    bq = PG.band_quantities(pt_model, k0)
    rd = PG.covariant_r(bq)
    for a in range(2):
        fd = PG.covariant_r_fd(pt_model, k0, a, h=1e-5, transport="wilson")
        for b in range(2):
            for c in range(2):
                Tsr = PG.multiplet_trace(bq, bq["r"][b], rd[a, c])[0, 2]
                Tfd = PG.multiplet_trace(bq, bq["r"][b], fd[c])[0, 2]
                assert abs(Tsr - Tfd) < 1e-7 * max(abs(Tsr), 1e-3)


def test_random_u2_gauge_invariance(pt_model):
    k = _k(5)
    ref = None
    pairs = []
    for seed in range(4):
        bq = PG.band_quantities(pt_model, k, gauge=seed)
        rd = PG.covariant_r(bq)
        T = np.array([PG.multiplet_trace(bq, bq["r"][b], rd[a, c]) for a in range(2) for b in range(2)
                      for c in range(2)])
        pairs.append((np.swapaxes(bq["r"][1], -1, -2) * rd[0, 1])[:, 0, 2])
        ref = T if ref is None else ref
        assert np.allclose(T, ref, atol=1e-12 * np.max(np.abs(ref)))
    assert np.max(np.abs(pairs[0] - pairs[1])) > 1e-3 * np.max(np.abs(ref))   # single pairs: gauge dependent


def test_abelian_recipe_fails(pt_model):
    k0 = _k(1)[0]
    bq = PG.band_quantities(pt_model, k0)
    rd = PG.covariant_r(bq)
    a, b, c = 0, 0, 1
    G = lambda fc, fb: (PG.multiplet_trace(bq, bq["r"][b], fc) - np.conj(PG.multiplet_trace(bq, bq["r"][c], fb)))[0, 2]
    ref = G(rd[a, c], rd[a, b])
    X = np.random.default_rng(2).normal(size=(4, 4)) + 1j * np.random.default_rng(3).normal(size=(4, 4))
    X = X + X.conj().T
    band, wil = [], []
    for alpha in (0.0, 1.0, 2.0):
        fb = PG.covariant_r_fd(pt_model, k0, a, h=1e-5, transport="band", twist=alpha * X)
        fw = PG.covariant_r_fd(pt_model, k0, a, h=1e-5, transport="wilson", twist=alpha * X)
        band.append(G(fb[c], fb[b])); wil.append(G(fw[c], fw[b]))
    assert np.allclose(wil, ref, atol=1e-8 * abs(ref))                       # non-Abelian: gauge invariant
    assert abs(band[0] - ref) < 1e-8 * abs(ref)                              # parallel-transport gauge: agrees
    assert abs(band[1] - ref) > 0.05 * abs(ref)                              # smooth twist: Abelian changes
    assert np.isclose(band[2] - band[0], 2 * (band[1] - band[0]), rtol=1e-4)   # linearly in the twist
    # degenerate partners treated as distinct bands (tol = 0): a different circular shift current
    g_na = PG.shift_tensor(pt_model, [2.0], N=30, broadening=0.1)["gyration"]
    g_ab = PG.shift_tensor(pt_model, [2.0], N=30, broadening=0.1, tol=0.0)["gyration"]
    assert np.max(np.abs(g_ab - g_na)) > 2 * np.max(np.abs(g_na))


def test_spin_sectors_add_up():
    full = PG.honeycomb_neel_table()                                         # Neel along z: s_z conserved
    up, dn = PG.honeycomb_neel_table(sector=+1), PG.honeycomb_neel_table(sector=-1)
    kw = dict(N=36, broadening=0.1)
    s4, su, sd = (PG.shift_tensor(t, W, **kw)["chi"] for t in (full, up, dn))
    assert np.max(np.abs(s4 - su - sd)) < 1e-12 * np.max(np.abs(s4))
    assert np.max(np.abs(s4)) > 1e-4
    i4, iu, idn = (PG.injection_current(t, W, **kw)["eta"] for t in (full, up, dn))
    assert np.max(np.abs(i4 - iu - idn)) < 1e-12 * np.max(np.abs(i4))
    # each sector has a linear shift current; PT makes the two cancel
    assert np.max(np.abs(PG.shift_tensor(up, W, **kw)["sigma"])) > 1e-2


def test_selection_rules(pt_model):
    kw = dict(N=40, broadening=0.1)
    st, ij = PG.shift_tensor(pt_model, W, **kw), PG.injection_current(pt_model, W, **kw)
    g, eta = np.max(np.abs(st["gyration"])), np.max(np.abs(ij["eta"].real))
    assert g > 1e-4 and eta > 1e-3
    assert np.max(np.abs(st["sigma"])) < 1e-12 * g                           # PT: no linear shift current
    assert np.max(np.abs(ij["eta"].imag)) < 1e-12 * eta                       # PT: no circular injection
    tT = PG.honeycomb_neel_table(J=0.0, lam=0.0, stagger=0.6, sector=+1)      # spinless, T-symmetric
    sT, iT = PG.shift_tensor(tT, W, **kw), PG.injection_current(tT, W, **kw)
    s_lin, e_circ = np.max(np.abs(sT["sigma"])), np.max(np.abs(iT["eta"].imag))
    assert s_lin > 1e-2 and e_circ > 1e-2
    assert np.max(np.abs(sT["gyration"])) < 1e-12 * s_lin                    # T: no gyration current
    assert np.max(np.abs(iT["eta"].real)) < 1e-12 * e_circ                   # T: no linear injection
    # the symmetric part of the full tensor is the linear shift current of shift_current (Abelian, non-degenerate)
    old = PG.shift_current(tT, W, **kw)["sigma"]
    for key, v in old.items():
        a, b, c = ("xyz".index(x) for x in key)
        assert np.allclose(v, sT["sigma"][:, a, b, c], atol=1e-12 * s_lin)


def test_lifting_the_degeneracy(pt_model):
    kw = dict(N=40, broadening=0.1)
    g0 = PG.shift_tensor(pt_model, [2.0, 2.5], **kw)["gyration"]
    e0 = PG.injection_current(pt_model, [2.0, 2.5], **kw)["eta"]
    lin = []
    for eps in (1e-4, 1e-5):
        te = PG.honeycomb_neel_table(neel=NEEL, stagger=eps)
        # splitting below the threshold: the degenerate (non-Abelian) result, to O(eps^2)
        g = PG.shift_tensor(te, [2.0, 2.5], tol=10 * eps, **kw)["gyration"]
        assert np.max(np.abs(g - g0)) < 1e-6 * np.max(np.abs(g0))
        # resolved splitting (Abelian formulas): continuous linear shift and injection currents
        st = PG.shift_tensor(te, [2.0, 2.5], **kw)
        lin.append(st["sigma"][:, 1, 1, 1] / eps)
        assert np.allclose(PG.injection_current(te, [2.0, 2.5], **kw)["eta"], e0, atol=1e-3 * np.max(np.abs(e0)))
    assert np.allclose(lin[0], lin[1], rtol=1e-3) and np.max(np.abs(lin[0])) > 1e-3
