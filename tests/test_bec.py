"""Magnon Bose-Einstein condensation and Josephson effects (qinetic.analysis.bec).

Thermodynamics on the square-lattice ferromagnet against the exact Bessel series of LSWT and the parabolic closed forms
(2D: logarithmic divergence, no BEC; 3D: zeta(3/2) critical density); two-mode Josephson dynamics against Smerzi et al.
(1997); the two-mode reduction against the full lattice Gross-Pitaevskii equation."""
import copy

import numpy as np
import pytest
from scipy.special import zeta

from qinetic.analysis import bec as B
from qinetic.inputs import config as C

JS, JZS, KA, BZ = 1.0, 0.5, 0.05, 0.2
GAP = BZ - KA                                     # B - K (2S - 1) at S = 1
BASE = {"model": {"S": 1.0}, "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0], "sites": [[0, 0]], "spins": [1]},
        "interaction": [{"type": "heisenberg", "J": -1.0, "shell": 1}], "anisotropy": {"K": KA}, "field": {"Bz": BZ}}


@pytest.fixture(scope="module")
def fm():
    return C.model_from_config(copy.deepcopy(BASE))


def film(L):
    c = copy.deepcopy(BASE)
    c["layers"] = {"number": L, "interlayer_distance": 1.0}
    c["interaction"] += [{"type": "heisenberg", "J": -JZS, "layers": [i, i + 1], "cutoff": 1.05} for i in range(L - 1)]
    return C.model_from_config(c)


# --------------------------------------------------------------------------------------------- closed-form helpers
def test_polylog_against_series():
    for s in (1.5, 2.5):
        for x in (0.05, 0.3, 1.4, 1.6, 4.0):
            l = np.arange(1, 20000)
            ref = np.sum(np.exp(-l * x) / l ** s)
            assert B.polylog_exp(s, x) == pytest.approx(ref, rel=1e-12, abs=1e-15)
    assert B.polylog_exp(1.5, 0.0) == pytest.approx(zeta(1.5), rel=1e-15)
    assert B.polylog_exp(2, 0.0) == pytest.approx(np.pi ** 2 / 6, rel=1e-15)


def test_band_minimum_and_mass(fm):
    bm = B.band_minimum(fm)
    assert bm["g"] == 1 and bm["E0"] == pytest.approx(GAP, abs=1e-12)
    assert np.allclose(bm["minima"][0]["M"], np.eye(2) / (2 * JS), rtol=1e-6)          # E = gap + JS k^2


def test_two_minima_at_finite_k():
    """Field-polarized J1 (FM) - J2 (AFM, two cells along x) square lattice: E(kx) has minima at cos k = |J1|/(4 J2),
    i.e. +-pi/3 for J2 = 0.5 (two condensate points, as in YIG); masses 1/E'' with E''_x = 2S(|J1| cos k - 4 J2 cos 2k)
    = 3, E''_y = 2 S |J1| = 2; E0 = B - 0.5."""
    cfg = {"model": {"S": 1.0}, "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0], "sites": [[0, 0]], "spins": [1]},
           "interaction": [{"type": "heisenberg", "J": -1.0, "shell": 1},
                           {"type": "heisenberg", "J": 0.5, "bonds": [[0, 0, 2, 0]]}], "field": {"Bz": 1.0}}
    m = C.model_from_config(cfg)
    bm = B.band_minimum(m)
    assert bm["g"] == 2 and bm["E0"] == pytest.approx(0.5, abs=1e-10)
    ks = sorted(abs(x["k"][0]) for x in bm["minima"])
    assert np.allclose([min(k, 2 * np.pi - k) for k in ks], np.pi / 3, atol=1e-5)
    assert np.allclose(np.diag(bm["minima"][0]["M"]), [1 / 3, 1 / 2], rtol=1e-5)
    T = 0.01                                                    # low T: two parabolic pockets
    gas = B.MagnonGas(m, 300)
    mu = 0.5 - 0.1 * T
    ref = B.parabolic_density_2d(mu, T, bm["m"], 0.5, g=2)
    assert gas.density(mu, T) == pytest.approx(ref, rel=0.02)   # lattice corrections O(T / bandwidth) ~ 1%


# --------------------------------------------------------------------------------------------- 2D thermodynamics
def test_grid_density_matches_exact_lattice_series(fm):
    T = 0.5
    gas = B.MagnonGas(fm, 200)
    assert gas.E0 == pytest.approx(GAP, abs=1e-12) and gas.g == 1
    for x in (0.5, 0.1, 0.02):                                   # delta / T; grid sums converge exponentially
        assert gas.density_below(x * T, T) == pytest.approx(B.square_lattice_density(x * T, T, JS), rel=1e-8)


def test_2d_logarithmic_divergence(fm):
    """dn / d ln(1/delta) -> m T / 2 pi (m = 1/(2 JS)): the parabolic closed form near the minimum; n diverges."""
    T = 0.5
    slope = [(B.square_lattice_density(d / 10, T, JS) - B.square_lattice_density(d, T, JS)) / np.log(10)
             for d in (1e-5 * T, 1e-6 * T)]
    ref = 0.5 / JS * T / (2 * np.pi)
    assert slope[-1] == pytest.approx(ref, rel=1e-5)
    assert abs(slope[-1] - ref) < abs(slope[0] - ref)           # O(delta) corrections
    with pytest.raises(ValueError):
        B.square_lattice_density(0.0, T, JS)


def test_2d_low_temperature_parabolic(fm):
    """At T << JS the whole lattice density is the parabolic one; leading correction F^2 -> 1 + T/(8 JS l)."""
    for T in (0.02, 0.05):
        for x in (1.0, 0.1, 1e-3):
            ratio = B.square_lattice_density(x * T, T, JS) / B.parabolic_density_2d(GAP - x * T, T, 0.5, GAP)
            assert 0 < ratio - 1 < T / (8 * JS)
    gas = B.MagnonGas(fm, 300)                                  # energy density, same order of agreement
    T = 0.02
    u = gas.energy_density(GAP - 0.2 * T, T)
    assert u == pytest.approx(B.parabolic_energy_2d(GAP - 0.2 * T, T, 0.5, GAP), rel=T / JS)


def test_2d_finite_grid_critical_density_grows_as_log_N(fm):
    """n_c(N) (condensate mode excluded) grows by (m T / pi) ln 2 per doubling of N: no BEC in the 2D limit."""
    T = 0.5
    nc = [B.MagnonGas(fm, N).critical_density(T) for N in (200, 400)]
    assert nc[1] - nc[0] == pytest.approx(0.5 * T / np.pi * np.log(2), rel=1e-3)   # observed O(N^-2): 5e-4 at 200
    frac = [B.MagnonGas(fm, N).condensate(0.3, T)["fraction"] for N in (100, 200, 400)]
    assert frac[0] > frac[1] > frac[2]                          # the condensate fraction vanishes with the size


# --------------------------------------------------------------------------------------------- 3D (stacked) gas
def test_3d_grid_against_lattice_series(fm):
    T = 0.5
    gas = B.MagnonGas(fm, 80, perpendicular=B.ferromagnetic_stacking(JZS), Nz=80)
    assert gas.density_below(0.1 * T, T) == pytest.approx(B.square_lattice_density(0.1 * T, T, JS, JZS), rel=1e-7)


def test_3d_critical_density_zeta32():
    """n_c(T) of the lattice -> zeta(3/2) m3 (T/2 pi)^{3/2}, m3 = sqrt(mx my mz) = (1/2JS) sqrt(1/2JzS), with the
    first lattice correction (T/(8 JS) + T/(16 JzS)) zeta(5/2)/zeta(3/2) (Hankel expansion of I_0)."""
    m3 = 0.5 / JS * np.sqrt(0.5 / JZS)
    for T in (0.01, 0.05):
        ratio = B.square_lattice_density(0.0, T, JS, JZS) / B.critical_density_3d(T, m3)
        first = (T / (8 * JS) + T / (16 * JZS)) * zeta(2.5) / zeta(1.5)
        assert ratio - 1 == pytest.approx(first, rel=0.5 * T)        # next order O(T^2): observed 0.43 T relative
    # T_c closed form is the inverse
    n = B.critical_density_3d(0.3, m3)
    assert B.critical_temperature_3d(n, m3) == pytest.approx(0.3, rel=1e-14)


def test_3d_condensate_fraction_converges(fm):
    """At n = 2 n_c, the finite-grid condensate fraction -> 1 - n_c/n = 1/2 (O(1/N), Richardson)."""
    T = 0.5
    nc = B.square_lattice_density(0.0, T, JS, JZS)
    f = {N: B.MagnonGas(fm, N, perpendicular=B.ferromagnetic_stacking(JZS), Nz=N).condensate(2 * nc, T)["fraction"]
         for N in (40, 80)}
    assert 2 * f[80] - f[40] == pytest.approx(0.5, abs=2e-3)
    ncN = {N: B.MagnonGas(fm, N, perpendicular=B.ferromagnetic_stacking(JZS), Nz=N).critical_density(T)
           for N in (40, 80)}
    assert 2 * ncN[80] - ncN[40] == pytest.approx(nc, rel=1e-3)


def test_film_subbands_and_density(fm):
    """[layers] film of L layers: subbands gap + 2 JzS (1 - cos(n pi / L)) (open stack, free surfaces), density per
    layer = average of the monolayer density over the subbands; per layer it approaches the 3D gas as 1/L."""
    T, d = 0.5, 0.05
    mono = B.MagnonGas(fm, 60)
    n3 = B.square_lattice_density(d, T, JS, JZS)
    dev = []
    for L in (2, 4):
        f = film(L)
        eps = GAP + 2 * JZS * (1 - np.cos(np.arange(L) * np.pi / L))
        assert np.allclose(B.physical_energies(f, np.zeros((1, 2)))[0], np.sort(eps), atol=1e-12)
        nf = B.MagnonGas(f, 60).density_below(d, T) / L
        assert nf == pytest.approx(np.mean([mono.density_below(d + e - GAP, T) for e in eps]), rel=1e-12)
        dev.append(L * (nf / n3 - 1))
    assert dev[1] < dev[0]                                       # L (n_L / n_3D - 1) settles (to ~2.35)


# --------------------------------------------------------------------------------------------- two-mode dynamics
TM = B.TwoMode(E1=0.0, E2=0.0, U1=0.01, U2=0.01, K=0.002)


def test_plasma_frequency():
    for Lam in (0.5, 4.0):
        NT = TM.NT_for_Lambda(Lam)
        wp = TM.plasma_frequency(NT)
        t = np.linspace(0, 12 * 2 * np.pi / wp, 6000)
        w = B.oscillation_frequency(t, TM.evolve(NT, 0.005, 0.0, t)["z"])
        assert w == pytest.approx(wp, rel=2e-5)                  # anharmonic shift O(z0^2) ~ 1e-5


def test_self_trapping_threshold():
    for z0, ph in ((0.6, 0.0), (0.9, 0.0), (0.6, np.pi)):
        assert B.self_trapping_threshold(z0, ph, iters=32) == pytest.approx(B.TwoMode.lambda_c(z0, ph), rel=1e-8)
    z0, lc = 0.6, B.TwoMode.lambda_c(0.6)
    t = np.linspace(0, 40 / TM.K, 4000)
    assert TM.evolve(TM.NT_for_Lambda(0.9 * lc), z0, 0.0, t)["z"].min() < -0.5    # Josephson oscillations
    assert TM.evolve(TM.NT_for_Lambda(1.1 * lc), z0, 0.0, t)["z"].min() > 0.1     # self-trapped


def test_dc_current_phase_relation_and_energy():
    NT = TM.NT_for_Lambda(2.0)
    t = np.linspace(0, 3000, 3000)
    r = TM.evolve(NT, 0.3, 1.0, t)
    assert np.allclose(r["I"], TM.critical_current(NT) * np.sqrt(1 - r["z"] ** 2) * np.sin(r["phi"]), rtol=1e-9,
                       atol=1e-12)
    dzdt = np.gradient(r["z"], t)                               # I = -dN1/dt = -(N_T/2) dz/dt
    assert np.allclose(-0.5 * NT * dzdt[5:-5], r["I"][5:-5], atol=2e-6 * TM.critical_current(NT))
    H = TM.energy(r["z"], r["phi"], 2.0)
    assert np.ptp(H) < 1e-8


def test_ac_josephson_rabi_and_mu_difference():
    """Lambda = 0: Rabi frequency sqrt(dE^2 + 4K^2) exactly; with interactions the phase winds at <Delta mu>."""
    tm = B.TwoMode(E1=0.02, E2=0.0, U1=0.0, U2=0.0, K=0.002)
    t = np.linspace(0, 40 * 2 * np.pi / 0.02, 20000)
    r = tm.evolve(1.0, 0.0, 0.0, t)
    assert B.oscillation_frequency(t, r["I"]) == pytest.approx(np.hypot(0.02, 0.004), rel=1e-6)
    tm = B.TwoMode(E1=0.05, E2=0.0, U1=0.01, U2=0.01, K=0.001)
    r = tm.evolve(1.0, 0.4, 0.0, t)
    dmu = np.mean(tm.E1 - tm.E2 + tm.U1 * r["N1"] - tm.U2 * r["N2"])
    rate = (r["phi"][-1] - r["phi"][0]) / (t[-1] - t[0])        # dphi/dt = mu_1 - mu_2 (phi = theta_2 - theta_1)
    assert rate == pytest.approx(np.hypot(dmu, 2 * tm.K), rel=1e-3)


# --------------------------------------------------------------------------------------------- lattice weak link
def test_weak_link_two_mode_parameters(fm):
    """K -> link JS / M (uniform blocks of M sites, first order in the link), U_j -> U / M, and the lattice link
    current is exactly sin(phi) with I_c -> 2 K sqrt(N1 N2) as the link weakens."""
    U = B.hartree_U_from_anisotropy(KA)
    M = 10
    for link in (0.005, 0.001):
        wl = B.weak_link_chain(fm, M, M, link=link)
        tm, info = B.two_mode_from_lattice(wl["H"], wl["left"], U)
        assert info["levels"][0] == pytest.approx(GAP, abs=1e-12)          # free surfaces: uniform state exact
        assert tm.K * M / (link * JS) == pytest.approx(1.0, abs=6 * link)  # O(link) correction
        assert tm.U1 * M / U == pytest.approx(1.0, abs=link)
        phis = np.linspace(-3, 3, 7)
        I = [B.link_current(wl["H"], wl["left"], B.lattice_initial(info, 2.0, 0.0, p)) for p in phis]
        ratio = np.array(I)[phis != 0] / np.sin(phis[phis != 0])
        assert np.ptp(ratio) < 1e-12 * abs(ratio[0])
        assert ratio[0] / tm.critical_current(2.0) == pytest.approx(1.0, abs=0.2 * link)


def test_lattice_gp_plasma_and_self_trapping(fm):
    """Full lattice GP vs the two-mode closed forms (two-mode error O(K / gap, U N / gap) ~ 1e-3 here)."""
    U = B.hartree_U_from_anisotropy(KA)
    wl = B.weak_link_chain(fm, 10, 10, link=0.02)
    H, left = wl["H"], wl["left"]
    tm, info = B.two_mode_from_lattice(H, left, U)
    NT = tm.NT_for_Lambda(2.0)
    wp = tm.plasma_frequency(NT)
    t = np.linspace(0, 8 * 2 * np.pi / wp, 2500)
    psi = B.lattice_gp(H, U, B.lattice_initial(info, NT, 0.01, 0.0), t)
    assert B.oscillation_frequency(t, B.imbalance(left, psi)) == pytest.approx(wp, rel=2e-3)
    z0 = 0.9
    lc = B.TwoMode.lambda_c(z0)
    t = np.linspace(0, 30 / tm.K, 1500)
    zl = [B.imbalance(left, B.lattice_gp(H, U, B.lattice_initial(info, tm.NT_for_Lambda(f * lc), z0, 0.0), t,
                                         rtol=1e-8))
          for f in (0.8, 1.25)]
    assert zl[0].min() < -0.8 and zl[1].min() > 0.3


def test_lattice_ac_josephson_field_step(fm):
    """A field step Delta B on the right block: the current oscillates at sqrt(Delta_mu^2 + 4K^2) ~ Delta B."""
    U = B.hartree_U_from_anisotropy(KA)
    dB = 0.02
    sym = B.weak_link_chain(fm, 10, 10, link=0.02)
    wl = B.weak_link_chain(fm, 10, 10, link=0.02, offset_right=dB)
    tm, info = B.two_mode_from_lattice(wl["H"], wl["left"], U, H_modes=sym["H"])
    assert tm.E2 - tm.E1 == pytest.approx(dB, rel=0.01)          # the right mode feels most of the step
    t = np.linspace(0, 20 * 2 * np.pi / dB, 4000)
    psi = B.lattice_gp(wl["H"], U, B.lattice_initial(info, 1e-4, 0.0, 0.0), t)
    w = B.oscillation_frequency(t, B.link_current(wl["H"], wl["left"], psi))
    assert w == pytest.approx(np.hypot(tm.E1 - tm.E2, 2 * tm.K), rel=2e-4)


def test_errors(fm):
    gas = B.MagnonGas(fm, 20)
    with pytest.raises(ValueError):
        gas.density(gas.E0 + 0.01, 0.5)
    neel_bdg = copy.deepcopy(NEEL)
    neel_bdg["lattice"].pop("spins")
    neel_bdg["lattice"]["directions"] = [[0, 0, 1], [0, 0, -1]]
    with pytest.raises(ValueError):
        B.weak_link_chain(C.model_from_config(neel_bdg), 4, 4)  # anomalous terms: not number conserving


def test_weak_link_of_bdg_ferromagnet(fm):
    """A collinear ferromagnet in BdG form (a [layers] film, as in tutorial 34's [bec.josephson]) has no anomalous
    blocks: its weak link is that of the number-conserving model (one layer: identical)."""
    a = B.weak_link_chain(film(1), 4, 5, link=0.1, offset_right=0.02)
    b = B.weak_link_chain(fm, 4, 5, link=0.1, offset_right=0.02)
    assert film(1).bdg and np.allclose(a["H"], b["H"], atol=1e-12)
    two = B.weak_link_chain(film(2), 4, 4)
    assert two["d"] == 2 and np.allclose(two["H"], two["H"].conj().T)


# --------------------------------------------------------------------------------------------- antiferromagnet
NEEL = {"model": {"S": 1.0}, "lattice": {"a1": [1.0, 1.0], "a2": [1.0, -1.0], "sites": [[0, 0], [1, 0]],
                                         "spins": [1, -1]},
        "interaction": [{"type": "heisenberg", "J": 1.0, "shell": 1}], "anisotropy": {"K": -0.05}, "field": {"Bz": 0.1}}
KA_N, B_N = 0.05, 0.1                                         # Ka = -K (2S - 1)


@pytest.fixture(scope="module")
def neel():
    return C.model_from_config(copy.deepcopy(NEEL))


def test_neel_spin_resolved_branches(neel):
    """Spin -1 and +1 branches against eps(k) +- B; the spin +1 gap eps(0) - B closes at the spin-flop field."""
    k = np.random.default_rng(3).uniform(-np.pi, np.pi, (50, 2))
    Em, Ep = B.spin_resolved_energies(neel, k)
    rm, rp = B.neel_square_energies(k, 1.0, KA_N, B_N)
    assert np.allclose(Em[:, 0], rm, atol=1e-12) and np.allclose(Ep[:, 0], rp, atol=1e-12)
    assert B.neel_gap(1.0, KA_N) == pytest.approx(np.sqrt(KA_N * (8 + KA_N)))
    gas = B.SpinResolvedGas(neel, 60)
    assert gas.branch[+1].E0 == pytest.approx(B.neel_gap(1.0, KA_N) - B_N, abs=1e-12)
    assert gas.branch[-1].E0 == pytest.approx(B.neel_gap(1.0, KA_N) + B_N, abs=1e-12)


def test_neel_two_chemical_potentials(neel):
    """Branch densities at their own chemical potentials against the closed-form dispersion summed on a fine grid;
    s = n_+ - n_-; the band minimum and mass m = 2 eps(0) / (4JS)^2 of the softer branch."""
    T = 0.05
    e0 = B.neel_gap(1.0, KA_N)
    mum, mup = e0 + B_N - 0.5 * T, e0 - B_N - T              # pockets resolved by the grid: exponential convergence
    gas = B.SpinResolvedGas(neel, 300)
    d = gas.density(mum, mup, T)
    x = (np.arange(1200) + 0.5) / 1200 * 2 * np.pi - np.pi          # the square-lattice zone, area 4 pi^2
    K = np.stack(np.meshgrid(x, x, indexing="ij"), -1)
    rm, rp = B.neel_square_energies(K, 1.0, KA_N, B_N)
    ref = lambda E, mu: np.sum(B.bose_occupation(E, mu, T)) / 1200 ** 2 / 2       # per area: cell area 2
    assert d["n_minus"] == pytest.approx(ref(rm, mum), rel=1e-6)
    assert d["n_plus"] == pytest.approx(ref(rp, mup), rel=1e-6)
    assert d["s"] == pytest.approx(d["n_plus"] - d["n_minus"])
    bm = B.band_minimum(neel)                                    # the lowest band is the spin +1 branch
    assert bm["E0"] == pytest.approx(e0 - B_N, abs=1e-9)
    assert bm["m"] == pytest.approx(B.neel_mass(1.0, KA_N), rel=1e-4)    # m = 2 eps(0) / (4JS)^2


def test_neel_branch_condensation(neel):
    """Above its finite-grid critical density the spin +1 branch condenses: n_th <= n_c, so the fraction is at least
    1 - n_c / n, on every grid.  Below it (spin -1 branch, n fixed) mu stays a finite distance below E_0, the lowest
    mode keeps O(1) magnons and its fraction falls as the number of k points, 1/N^2 (no macroscopic occupation; a
    1/N fall would mean a condensate in a pocket under-resolved by the grid)."""
    T = 0.05
    frac = {}
    for N in (100, 200):
        gas = B.SpinResolvedGas(neel, N)
        if N == 100:
            n_plus = 3 * gas.branch[+1].critical_density(T)
            n_minus = 0.5 * gas.branch[-1].critical_density(T)
        c = gas.condensate(n_minus, n_plus, T)
        assert 1 - gas.branch[+1].critical_density(T) / n_plus <= c[+1]["fraction"] < 1
        frac[N] = c[-1]["fraction"]
    assert frac[200] / frac[100] < 0.35                          # ~ 1/4


# --------------------------------------------------------------------------------------------- two minima
J1J2 = {"model": {"S": 1.0}, "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0], "sites": [[0, 0]], "spins": [1]},
        "interaction": [{"type": "heisenberg", "J": -1.0, "shell": 1},
                        {"type": "heisenberg", "J": 0.5, "bonds": [[0, 0, 2, 0]]}], "field": {"Bz": 1.0}}


def test_window_and_condensate_distribution():
    """Minima at kx = +-pi/3: a window over the whole zone reproduces the full grid; the condensate of the ideal
    gas is shared equally by the two minima."""
    m = C.model_from_config(copy.deepcopy(J1J2))
    T = 0.05
    full = B.MagnonGas(m, 120, shift=0.5)
    win = B.MagnonGas.window(m, (0.0, 2 * np.pi), (0.0, 2 * np.pi), N=120)
    assert win.density_below(0.3 * T, T) == pytest.approx(full.density_below(0.3 * T, T), rel=1e-10)
    gas = B.MagnonGas(m, 300)                                    # contains kx = +-pi/3 (50 / 300 of the zone)
    assert gas.g == 2
    dist = gas.condensate_distribution(5 * gas.critical_density(T), T)
    top = dist[:2]
    assert top[0]["n"] == pytest.approx(top[1]["n"], rel=1e-12)
    kx = sorted((t["k"][0] + np.pi) % (2 * np.pi) - np.pi for t in top)
    assert np.allclose(kx, [-np.pi / 3, np.pi / 3], atol=1e-12)


def test_two_condensate_split():
    """Contact interaction between condensates at +-k_min of a Bravais lattice: A = B = 1, C = 0, so W = 4 > 2A:
    a single condensate for U > 0, an equal split for U < 0; the minimizer against a brute-force scan."""
    m = C.model_from_config(copy.deepcopy(J1J2))
    A1, A2, Bc, Cc = B.contact_coefficients(m, [np.pi / 3, 0], [-np.pi / 3, 0])
    assert (A1, A2, Bc, Cc) == (pytest.approx(1.0), pytest.approx(1.0), pytest.approx(1.0), 0.0)
    assert not B.two_condensate_split(1.0, A1, A2, Bc, Cc, U=1.0)["shared"]
    r = B.two_condensate_split(1.0, A1, A2, Bc, Cc, U=-1.0)
    assert r["shared"] and r["n1"] == pytest.approx(0.5)
    # k1 - k2 = pi/2: 2 (k1 - k2) = pi is no reciprocal vector; with k = +-pi/2, 2 (k1 - k2) = 2 pi: umklapp C = 1
    assert abs(B.contact_coefficients(m, [np.pi / 2, 0], [-np.pi / 2, 0])[3]) == pytest.approx(1.0)
    for A1, A2, Bc, Cc, U in ((1.0, 0.7, 0.2, 0.0, 1.0), (1.0, 1.3, 0.1, 0.3, 1.0), (0.5, 0.6, 0.4, 0.0, -1.0)):
        x = np.linspace(0, 2.0, 200001)
        W = 4 * Bc - 2 * abs(Cc) * np.sign(U)
        e = 0.5 * U * (A1 * x ** 2 + A2 * (2 - x) ** 2 + W * x * (2 - x))
        r = B.two_condensate_split(2.0, A1, A2, Bc, Cc, U)
        assert r["e"] == pytest.approx(e.min(), abs=1e-9)


def test_dipolar_film_two_pockets():
    """Backward-volume minima of a dipolar YIG film (models.dipolar, L = 5 layers): a window with k_y = 0 on the grid
    finds the two degenerate states at +-k (g = 2), which share the condensate equally."""
    from qinetic.models import dipolar as DP
    p = DP.yig_film(50e-9, 1000.0, cell=8)
    m = DP.film_ferromagnet(p["L"], p["S"], p["J"], B=p["h"], Ed=p["Ed"])
    pk = DP.pocket(m, 4 * DP.backward_volume_minimum(p["d"], p["h"], p["wM"], p["wex"])["k_min"])
    a, b = 2 * pk["k_min"], 0.5 * pk["k_min"]
    gas = B.MagnonGas.window(m, (-a, a), (-b, b), N=(40, 21), bands=1, degen_tol=1e-9)
    assert gas.g == 2
    T = 0.01
    top = gas.condensate_distribution(5 * gas.critical_density(T), T)[:2]
    assert np.allclose(top[0]["k"], -top[1]["k"], atol=1e-14) and abs(top[0]["k"][1]) < 1e-14
    assert top[0]["n"] == pytest.approx(top[1]["n"], rel=1e-6)
    assert abs(abs(top[0]["k"][0]) - pk["k_min"]) <= a / 40 + 1e-12
