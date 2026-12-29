"""Four-magnon (quartic) scattering of collinear antiferromagnets with Bogoliubov magnons
(qinetic.engines.magnon_interactions.AntiferromagnetQuartic and the AFM branch of channels.FourMagnonChannel):
LSWT equal to the package's collinear model, Hartree-Fock (Oguchi's Z_c and the 1/S ground-state energy of the
square-lattice AFM), the ferromagnetic limit of the vertex and of the Born rate (FerromagnetQuartic), Hermiticity and
the Dyson-Maleev / Holstein-Primakoff equality on shell, Goldstone decoupling, PT symmetry of the Neel honeycomb AFM,
and the grid collision operator (symmetry, positivity, conservation laws)."""
import numpy as np
import pytest

from qinetic.engines import channels as CH
from qinetic.engines import lifetimes as LT
from qinetic.engines import magnon_interactions as MI
from qinetic.inputs import config as C

R_OGUCHI = 0.157947          # 1 - <sqrt(1 - gamma^2)>, square lattice (Oguchi 1960; Hamer et al. 1992)


def honeycomb_cfg(D2=0.3, K=-0.1, Bz=0.0, S=1.0):
    return {"model": {"S": S, "quantum_anisotropy": True},
            "lattice": {"a1": [np.sqrt(3), 0.0], "a2": [np.sqrt(3) / 2, 1.5], "sites": [[0.0, 0.0], [0.0, -1.0]],
                        "names": ["A", "B"], "spins": [1, -1]},
            "interaction": [{"type": "heisenberg", "J": 1.0, "shell": 1}, {"type": "dmi", "D": D2, "shell": 2}],
            "anisotropy": {"K": K}, "field": {"Bz": Bz}}


def shell_k3(m, bands, k1, k2, direction):
    """k3 = s direction on the energy shell E1 + E2 = E3 + E4 (bands (b1, b2, b3, b4)), by bisection."""
    b1, b2, b3, b4 = bands
    Etot = m.energies(k1)[b1] + m.energies(k2)[b2]
    f = lambda s: m.energies(s * direction)[b3] + m.energies(k1 + k2 - s * direction)[b4] - Etot
    lo, hi = 1e-12, 5 * (np.linalg.norm(k1) + np.linalg.norm(k2))
    assert f(lo) * f(hi) <= 0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if f(lo) * f(mid) <= 0 else (mid, hi)
    return 0.5 * (lo + hi) * direction


@pytest.fixture(scope="module")
def hc():
    return MI.AntiferromagnetQuartic.from_config(honeycomb_cfg())


def test_lswt_equals_collinear_model(hc):
    rng = np.random.default_rng(0)
    k = rng.uniform(-4, 4, (40, 2))
    for Bz in (0.0, 0.2):
        cfg = honeycomb_cfg(Bz=Bz)
        m = MI.AntiferromagnetQuartic.from_config(cfg)
        assert np.allclose(m.bloch(k), C.model_from_config(cfg).H(k), atol=1e-13)
        assert np.allclose(m.quadratic_model().H(k), C.model_from_config(cfg).H(k), atol=1e-13)
    assert np.allclose(MI.AntiferromagnetQuartic.honeycomb().bloch(k), hc.bloch(k), atol=1e-14)
    sq = MI.AntiferromagnetQuartic.square(S=0.5)
    assert np.allclose(np.sort(sq.energies(k), 1), np.sort(MI.square_afm(0.5).spectrum(k), 1), atol=1e-12)


def test_closed_form_bogoliubov_equals_colpa(hc):
    k = np.random.default_rng(1).uniform(-4, 4, (30, 2))
    E, t = hc.modes(k)
    hc._fast = False
    try:
        E2, t2 = hc.modes(k)
    finally:
        hc._fast = True
    assert np.allclose(E, E2, atol=1e-10)
    for T in (t, t2):                                         # para-unitary columns of K = eta h
        for b, sgn in ((0, 1.0), (1, -1.0)):
            assert np.allclose(np.einsum("ki,i,ki->k", np.conj(T[:, :, b]), hc.eta, T[:, :, b]), sgn)


def test_square_hartree_fock_oguchi():
    for S in (0.5, 1.5):
        m = MI.AntiferromagnetQuartic.square(S=S)
        hf = m.hartree_fock(0.0, N=64)                       # mesh error of the BZ averages < 1e-6 at N = 64
        ref = MI.hartree_fock(MI.square_afm(S), 0.0, N=64)
        k = np.random.default_rng(2).uniform(-3, 3, (10, 2))
        Z = hf.spectrum(k) / hf.lswt_spectrum(k)
        assert np.allclose(Z, ref.factors[0], rtol=1e-10)                       # = CollinearHeisenberg
        assert np.allclose(Z, 1 + R_OGUCHI / (2 * S), atol=3e-6)                 # Oguchi 1960
        assert abs(hf.energy - ref.energy) < 1e-10
        assert abs(hf.energy / 2 + 2 * (S + R_OGUCHI / 2) ** 2) < 2e-6           # E/N = -2J(S + r/2)^2
        assert abs(hf.lswt_energy / 2 + 2 * S * S + 2 * S * R_OGUCHI) < 2e-6     # LSWT: -2JS^2 - 2JS r
    hfT = MI.AntiferromagnetQuartic.square(S=0.5).hartree_fock(0.2, N=32)
    refT = MI.hartree_fock(MI.square_afm(0.5), 0.2, N=32)
    assert abs(hfT.energy - refT.energy) < 1e-10


def test_honeycomb_hartree_fock_converges(hc):
    hf = hc.hartree_fock(0.0, N=24)
    assert hf.converged
    assert hf.energy < hf.lswt_energy                         # quartic (zero-point) correction lowers <H>
    k = np.array([[0.4, 0.1], [1.5, 0.7]])
    assert np.all(hf.spectrum(k) != hf.lswt_spectrum(k))


def test_ferromagnet_limit():
    fm = MI.FerromagnetQuartic.square(S=1.0, J=1.0, h=0.1)
    bonds = [(0, 0, (1, 0), -1.0, 0.0), (0, 0, (0, 1), -1.0, 0.0)]
    fq = MI.AntiferromagnetQuartic([[1, 0], [0, 1]], [1], 1.0, bonds, B=0.1)
    rng = np.random.default_rng(3)
    k1, k2, k3 = (rng.uniform(-3, 3, (8, 2)) for _ in range(3))
    k4 = k1 + k2 - k3
    assert np.allclose(fq.amplitude([(0, k1), (0, k2)], [(0, k3), (0, k4)]), 4 * fm.vertex(k3, k4, k1, k2),
                       rtol=1e-12, atol=1e-12)                # M = 4 V, the Born rate (16 pi/N^2) |V|^2
    k = np.array([0.3, 0.1])
    qp, kp = CH.default_patches(fm, k, 0.3, n_q=12, n_kp=40)
    r_fm = fm.relaxation_rate(k, 0.3, qp, kp)
    assert abs(fq.relaxation_rate(k, 0, 0.3, q_patch=qp, kp_patch=kp, bracket="difference") / r_fm - 1) < 1e-9
    assert abs(fq.relaxation_rate(k, 0, 0.3, q_patch=qp, kp_patch=kp) / r_fm - 1) < 2e-2       # same on shell
    assert fq.combos("1-3", 0) == [] and fq.combos("3-1", 0) == []          # number conserving


def test_vertex_hermitian_and_representations_agree_on_shell():
    rng = np.random.default_rng(4)
    for m in (MI.AntiferromagnetQuartic.square(S=0.5), MI.AntiferromagnetQuartic.honeycomb()):
        k1, k2, k3 = (rng.uniform(-3, 3, (6, 2)) for _ in range(3))
        k4 = k1 + k2 - k3
        a = m.amplitude([(0, k1), (1, k2)], [(0, k3), (1, k4)])
        b = m.amplitude([(0, k3), (1, k4)], [(0, k1), (1, k2)])
        assert np.allclose(a, np.conj(b), atol=1e-12 * np.abs(a).max())
        e = m.amplitude([(0, k1)], [(0, k2), (0, k3), (1, k1 - k2 - k3)])
        f = m.amplitude([(0, k2), (0, k3), (1, k1 - k2 - k3)], [(0, k1)])
        assert np.allclose(e, np.conj(f), atol=1e-12 * np.abs(e).max())
        with pytest.raises(ValueError):                       # S^z violating: alpha alpha -> alpha beta
            m.amplitude([(0, k1), (0, k2)], [(0, k3), (1, k4)])
    hp, dm = MI.AntiferromagnetQuartic.square(S=0.5), MI.AntiferromagnetQuartic.square(S=0.5, vertex="dyson")
    for bands in ((0, 0, 0, 0), (0, 1, 0, 1), (0, 1, 1, 0)):
        k1, k2 = rng.uniform(-1.5, 1.5, (2, 2))
        d = np.array([0.6, 0.8])
        k3 = shell_k3(hp, bands, k1, k2, d)
        legs = ([(bands[0], k1), (bands[1], k2)], [(bands[2], k3), (bands[3], k1 + k2 - k3)])
        Mh, Md = hp.amplitude(*legs), dm.amplitude(*legs)
        assert abs(abs(Mh) - abs(Md)) < 1e-8 * abs(Mh)
        k1o = k1 + 0.05
        legs = ([(bands[0], k1o), (bands[1], k2)], [(bands[2], k3), (bands[3], k1o + k2 - k3)])
        assert abs(abs(hp.amplitude(*legs)) - abs(dm.amplitude(*legs))) > 1e-4    # they differ off shell


def test_goldstone_decoupling_square():
    """On shell, |M| stays finite as all momenta -> 0 although every Bogoliubov amplitude grows as k^-1/2
    (the product of four would grow as lambda^-2)."""
    sq = MI.AntiferromagnetQuartic.square(S=0.5)
    b1, b2, d = np.array([1.0, 0.3]), np.array([0.4, 0.9]), np.array([np.cos(0.7), np.sin(0.7)])
    for bands in ((0, 0, 0, 0), (0, 1, 0, 1)):
        vals = []
        for lam in (1e-2, 1e-3):
            k1, k2 = lam * b1, lam * b2
            k3 = shell_k3(sq, bands, k1, k2, d)
            vals.append(abs(sq.amplitude([(bands[0], k1), (bands[1], k2)], [(bands[2], k3), (bands[3], k1 + k2 - k3)])))
        assert abs(vals[1] / vals[0] - 1) < 2e-2
    _, t = sq.modes(1e-3 * b1)
    assert abs(t[0, 0]) > 10                                  # u ~ (2 c k)^-1/2 large


def test_pt_symmetry_alpha_beta_rates(hc):
    k = np.array([0.4, 0.15])
    ra = hc.relaxation_rate(k, 0, 0.7, n_q=8, n_kp=24, by_process=True)
    rb = hc.relaxation_rate(k, 1, 0.7, n_q=8, n_kp=24, by_process=True)
    for p in ra:
        assert abs(ra[p] - rb[p]) <= 1e-10 * max(abs(ra[p]), 1e-300)
    assert ra["2-2"] > 0 and ra["1-3"] == 0.0                 # 1 -> 3 closed at the band bottom (E < 3 E_min)


def test_grid_operator(hc):
    T = 0.7
    model = hc.quadratic_model()
    st = LT.grid_states(model, 8, (0, np.inf), 0.3, shift=0.5)
    K, asym = hc.process_matrix(st, T, 0.3, return_asymmetry=True)
    assert asym < 1e-12                                       # rows from every mode's own counting agree
    ev = np.linalg.eigvalsh(K)
    assert ev.min() > -1e-12 * ev.max()                       # H theorem
    alpha = st.band == 0
    sz = np.where(alpha, -1.0, 1.0)
    assert np.abs(K @ sz).max() < 1e-12 * np.abs(K).max()                     # S^z (all processes)
    K22 = hc.process_matrix(st, T, 0.3, processes=("2-2",))
    for x in (alpha * 1.0, (~alpha) * 1.0):                                    # N_alpha, N_beta (2-2)
        assert np.abs(K22 @ x).max() < 1e-12 * np.abs(K22).max()
    assert np.abs(K @ alpha).max() > 1e-6 * np.abs(K).max()                    # 1-3 / 3-1 change N_alpha
    rows = np.array_split(np.arange(st.P), 3)                                   # row slices for separate jobs
    Kr = np.vstack([hc.process_matrix(st, T, 0.3, rows=x) for x in rows])
    assert np.allclose(0.5 * (Kr + Kr.T), K, rtol=0, atol=1e-14 * np.abs(K).max())
    # crystal momentum: low-energy states only (no umklapp among them)
    st2 = LT.grid_states(model, 16, (0.0, 1.15), 0.08, shift=0.5, pad=0.0)
    K2 = hc.process_matrix(st2, 0.3, 0.08, processes=("2-2",))
    kk = st2.momentum()
    assert np.max(np.linalg.norm(kk, axis=1)) < 0.25 * np.linalg.norm(hc.b[0])
    for x in (kk[:, 0], kk[:, 1]):
        assert np.abs(K2 @ x).max() < 1e-12 * np.abs(K2).max() * np.abs(x).max()


def test_channel_and_all_channels(hc):
    T = 0.7
    model = hc.quadratic_model()
    st = LT.grid_states(model, 6, (0, np.inf), 0.3, shift=0.0)      # unshifted: the grid is C3 symmetric
    opts = dict(n_q=6, n_kp=18)
    ch = CH.FourMagnonChannel(hc, T, rate_options=opts)
    r = ch.rates(st)
    reps, inv = ch.representatives(st)
    ks, bands = reps
    assert len(ks) < st.P                                     # C3 orbits
    for i in (0, st.P // 3, st.P - 1):
        assert abs(r[i] / hc.relaxation_rate(st.k[i], st.band[i], T, **opts) - 1) < 1e-8
    S = (st.m * st.weights(T))[:, None] * ch.operator(st)
    assert np.abs(S - S.T).max() < 1e-12 * np.abs(S).max()
    chans = CH.all_channels(model, st, T, alpha=1e-3, four_magnon=dict(fm=hc, rate_options=opts))
    assert "four-magnon" in chans and isinstance(chans["four-magnon"], CH.FourMagnonChannel)
    life = LT.Lifetimes(st, chans, T=T)
    assert np.allclose(life.rates()["four-magnon"], r)
    cal = CH.FourMagnonChannel(hc, T, operator="callaway", rate_options=opts)
    cal._cache = ch._cache
    Sc = (st.m * st.weights(T))[:, None] * cal.operator(st)
    assert np.abs(Sc @ st.momentum()).max() < 1e-10 * np.abs(Sc).max()        # Callaway: conserves momentum
    with pytest.raises(ValueError):
        ch.rates(LT.grid_states(C.model_from_config(honeycomb_cfg(D2=0.1)), 6, (0, np.inf), 0.3, shift=0.0))


# ------------------------------------------------------------------ long wavelengths: O(3) sigma model, 3D lattice
def sigma_model_amplitude(m, bands, ks, c, rho_s):
    """|M| of the O(3) nonlinear sigma model (module text of magnon_interactions, section 4), with the lattice energies
    of m on shell: M = c^4 Atilde / (4 v_c rho_s sqrt(w1 w2 w3 w4)), Atilde = s (aa -> aa) or u = (p1 - p4)^2
    (ab -> ab), four-vectors (w/c, k).  S. Weinberg, PRL 17, 616 (1966): A = (s d_ab d_cd + t d_ac d_bd + u d_ad d_bc)
    /F^2, F^2 = rho_s/c; the circular magnons alpha = (pi_1 + i pi_2)/sqrt2, beta = conj."""
    w = [m.energies(k)[b] for k, b in zip(ks, bands)]
    k1, k2, k3, k4 = ks
    if bands[1] == bands[0]:
        At = (w[0] + w[1]) ** 2 / c ** 2 - np.sum((k1 + k2) ** 2)
    else:
        At = (w[0] - w[3]) ** 2 / c ** 2 - np.sum((k1 - k4) ** 2)
    vc = abs(np.linalg.det(m.a))
    return c ** 4 * abs(At) / (4 * vc * rho_s * np.sqrt(w[0] * w[1] * w[2] * w[3]))


@pytest.mark.parametrize("dim", [2, 3])
def test_on_shell_vertex_is_the_sigma_model_amplitude(dim):
    """Long-wavelength on-shell four-magnon amplitude of the Heisenberg AFM (square and simple cubic, S = 1/2) equals
    the tree amplitude of the O(3) nonlinear sigma model with the classical rho_s = J S^2, chi_perp = 1/(2zJ):
    the absolute normalization of the vertex that enters the Born rates."""
    S = 0.5
    if dim == 2:
        m = MI.AntiferromagnetQuartic.square(S=S)
        b1, b2, d = np.array([1.0, 0.3]), np.array([0.4, 0.9]), np.array([np.cos(0.7), np.sin(0.7)])
        c = 2 * np.sqrt(2) * S
    else:
        m = MI.AntiferromagnetQuartic.cubic(S=S)
        b1, b2 = np.array([1.0, 0.3, -0.2]), np.array([0.4, 0.9, 0.5])
        d = np.array([0.6, 0.7, 0.3]) / np.linalg.norm([0.6, 0.7, 0.3])
        c = 2 * np.sqrt(3) * S
    rho = S ** 2
    for bands in ((0, 0, 0, 0), (0, 1, 0, 1)):
        devs = []
        for lam in (2e-2, 5e-3):
            k1, k2 = lam * b1, lam * b2
            k3 = shell_k3(m, bands, k1, k2, d)
            ks = (k1, k2, k3, k1 + k2 - k3)
            M = abs(m.amplitude([(bands[0], k1), (bands[1], k2)], [(bands[2], k3), (bands[3], ks[3])]))
            devs.append(M / sigma_model_amplitude(m, bands, ks, c, rho) - 1)
        assert abs(devs[1]) < 2e-3 and abs(devs[1]) < abs(devs[0]) + 1e-4


def test_cubic_lswt_dispersion():
    S = 0.5
    m = MI.AntiferromagnetQuartic.cubic(S=S)
    rng = np.random.default_rng(3)
    k = rng.uniform(-np.pi, np.pi, (50, 3))
    gam = np.mean(np.cos(k), axis=-1)
    E = m.energies(k)
    ref = 6 * S * np.sqrt(1 - gam ** 2)
    assert np.max(np.abs(E - ref[:, None])) < 1e-10
    assert abs(m.cell_area - 2.0) < 1e-12 and abs(m.bz_area - 4 * np.pi ** 3) < 1e-9


def test_tetrahedron_delta_integral_is_exact_for_linear_functions():
    """int g delta(f) d^3q over the unit cube for linear f, g: the area of the plane section times g at its centroid
    (closed forms), on a coarse Box (the method is exact for linear data)."""
    B = MI.Box(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), 5)
    X = B.vertices()
    x, y, z = X[..., 0], X[..., 1], X[..., 2]
    assert abs(MI.delta_integral_3d(x - 0.37, 1 + y, B.volume() / 125) - 1.5) < 1e-12
    # oblique plane x + y + z = 1/2 (corner triangle), |grad f| = sqrt3, area sqrt3/8: int delta(f) = 1/8
    assert abs(MI.delta_integral_3d(x + y + z - 0.5, np.ones_like(x), B.volume() / 125) - 0.125) < 1e-12
    # with g = x: centroid x = 1/6 -> 1/48
    assert abs(MI.delta_integral_3d(x + y + z - 0.5, x, B.volume() / 125) - 1 / 48) < 1e-12
    # plane x + y + z = 3/2 (hexagon, area (3 sqrt3)/4): int delta = 3/4
    assert abs(MI.delta_integral_3d(x + y + z - 1.5, np.ones_like(x), B.volume() / 125) - 0.75) < 1e-12


def test_cubic_born_rate_runs_and_is_positive():
    m = MI.AntiferromagnetQuartic.cubic(S=0.5)
    T = 0.3
    h = 8 * T / (2 * np.sqrt(3) * 0.5)
    k = np.array([0.05, 0.02, 0.01])
    r = m.relaxation_rate(k, 0, T, q_patch=MI.Box.cube(np.zeros(3), h, 6), kp_patch=MI.Box.cube(np.zeros(3), h + 0.2, 10),
                          by_process=True)
    assert r["2-2"] > 0 and r["1-3"] + r["3-1"] < 1e-8 * r["2-2"]
