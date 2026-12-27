"""Adapters of the package's scattering mechanisms to the microscopic-lifetimes API (engines/channels.py):
magnon-phonon (exchange striction), electron-magnon (s-d exchange, both sides), four-magnon (ferromagnet, Born) and
the all_channels recipe."""
import numpy as np
import pytest

from qinetic.engines import channels as CH
from qinetic.engines import interspecies as IS
from qinetic.engines import lifetimes as LT
from qinetic.engines import magnon_interactions as MI
from qinetic.engines import responses as RS
from qinetic.engines.kinetic import QKTGrid
from qinetic.inputs import config as CFG
from qinetic.models import vertices as V
from qinetic.models.lattice import Lattice
from qinetic.models.phonons import build_phonons, spring_block
from qinetic.models.quadratic import build_quadratic

SZ = np.diag([0.5, -0.5])
SQ_BONDS = [(0, 0, 1, 0), (0, 0, 0, 1)]


def _lat(n):
    return Lattice(np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.zeros((n, 2)))


def _magnet(J=0.2, S=1.0, gap=0.02):
    return build_quadratic(_lat(1), onsite=[(0, 4 * J * S + gap)], hoppings=[(0, 0, 1, 0, -J * S), (0, 0, 0, 1, -J * S)],
                           charges={"spin": [-1]}, statistics="bose")


def _electrons(D_sd=0.05, mu=-3.0, t=1.0):
    return build_quadratic(_lat(2), onsite=[(0, -D_sd / 2), (1, D_sd / 2)],
                           hoppings=[(o, o, a, b, -t) for o in (0, 1) for a, b in ((1, 0), (0, 1))],
                           charges={"charge": [-1, -1], "sz": [0.5, -0.5]}, statistics="fermi", mu=mu)


def _phonons(lat, kL=0.04, kT=0.01, m=1.0):
    return build_phonons(lat, [m], [(0, 0, a, b, spring_block([a, b], kL=kL, kT=kT))
                                    for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))], directions="xy")


SQ3 = np.sqrt(3.0)
R_NN = [(0, 0), (0, 1), (-1, 1)]


def _afm(Bz=0.05, K=-0.01):
    cfg = {"model": {"name": "honeycomb AFM", "S": 1.0},
           "lattice": {"a1": [SQ3, 0.0], "a2": [SQ3 / 2, 1.5], "sites": [[0.0, 0.0], [0.0, -1.0]], "spins": [1, -1]},
           "interaction": [{"type": "heisenberg", "J": 1.0, "shell": 1}],
           "anisotropy": {"K": K}, "field": {"Bz": Bz}}
    return CFG.model_from_config(cfg)


def _hc_phonons(lat, kL=1.5, kT=0.3, m=1.0):
    blocks = [(i, j, n1, n2, spring_block(d, kL=kL, kT=kT)) for i, j, n1, n2, d, r in lat.all_bonds(2)
              if abs(r - 1.0) < 1e-9]
    return build_phonons(lat, [m, m], blocks, directions="xy")


def _operator_checks(life, ch, st, T):
    """s C (s = m (-df0/dE)) symmetric and positive semidefinite."""
    C = ch.operator(st)
    S = (st.m * st.weights(T))[:, None] * C
    sc = np.abs(S).max()
    assert np.abs(S - S.T).max() < 1e-12 * sc
    assert np.linalg.eigvalsh(0.5 * (S + S.T)).min() > -1e-10 * sc
    return C


# ====================================================================== magnon-phonon
def _parts(coll, T):
    """Absorption and emission parts of the native carrier rates Interspecies.rates (number-conserving carriers)."""
    fi, ff, N = coll._factors(T)
    s = coll.A.s
    return (np.bincount(coll.ia, coll.W * (N - s * ff), coll.nA),
            np.bincount(coll.fa, coll.W * (1 + N + s * fi), coll.nA))


def _native_checks(ch, st, T, model, picks, resolve=None):
    """Channel rates = Interspecies.rates at the grid index of every state (ik * nb + band, the same flattening);
    absorption, emission and total = carrier_rate_at (an independent route; both use the final carrier's energy)."""
    r = ch.rates(st)
    idx = ch.modes(st)
    assert np.array_equal(idx, st.grid[2] * ch.coll.A.nb + st.band)
    GA, _ = ch.coll.rates(T)
    assert np.array_equal(r, GA.ravel()[idx])
    ab, em = _parts(ch.coll, T)
    assert np.allclose(r, ab[idx] + em[idx], rtol=1e-12, atol=0.0)
    for i in picks:
        ref = IS.carrier_rate_at(model, st.k[i], int(st.band[i]), ch.coll.B, ch.coll.vertex, T, sigma=ch.coll.sigma,
                                 resolve=resolve)
        assert np.isclose(ab[idx[i]], ref["absorption"], rtol=1e-10, atol=1e-14 * np.max(r))
        assert np.isclose(em[idx[i]], ref["emission"], rtol=1e-10, atol=1e-14 * np.max(r))
        assert np.isclose(r[i], ref["total"], rtol=1e-10, atol=1e-14 * np.max(r))
    return r


def test_fm_magnon_phonon_rates_are_the_native_rates():
    mag, T, sig = _magnet(), 0.1, 0.05
    ph = _phonons(mag.lattice)
    st = LT.grid_states(mag, 16, (0.0, np.inf), 0.05, shift=0.5)
    ch = CH.magnon_phonon_channel(mag, ph, 0.5, 1.0, SQ_BONDS, st, T, sig, shift=0.5)
    r = _native_checks(ch, st, T, mag, (0, 37, 101, st.P - 1))
    life = LT.Lifetimes(st, {"magnon-phonon": ch}, T=T)
    assert np.array_equal(life.rates()["magnon-phonon"], r)
    _operator_checks(life, ch, st, T)
    with pytest.raises(ValueError):
        LT.Lifetimes(st, {"mp": ch}).transport_times()                  # inelastic: the temperature is needed


def test_afm_magnon_phonon_alpha_and_beta_rates():
    """Neel honeycomb AFM (reduced basis): alpha (L > 0) and beta (L < 0 columns, momentum -k) states get the native
    Bogoliubov rates, pair processes included."""
    mag, T, sig = _afm(), 0.4, 0.08
    ph = _hc_phonons(mag.lattice)
    bonds = [(0, 1, a, b) for a, b in R_NN]
    st = LT.grid_states(mag, 12, (0.0, np.inf), sig, shift=0.5)
    ch = CH.magnon_phonon_channel(mag, ph, 0.3, 1.0, bonds, st, T, sig, shift=0.5)
    assert ch.coll.n_pairs > 0
    r = ch.rates(st)
    beta = np.linalg.norm(st.u, axis=1) == 0
    assert beta.any() and (~beta).any()
    for i in list(np.flatnonzero(beta)[:3]) + list(np.flatnonzero(~beta)[:3]):
        ref = IS.carrier_rate_at(mag, st.k[i], int(beta[i]), ch.coll.B, ch.coll.vertex, T, sigma=sig)["total"]
        assert np.isclose(r[i], ref, rtol=1e-9)
    _operator_checks(LT.Lifetimes(st, {"mp": ch}, T=T), ch, st, T)


# ====================================================================== electron-magnon (s-d)
def test_sd_electron_side_rates():
    el, mag, T, sig = _electrons(), _magnet(), 0.1, 0.05
    st = LT.grid_states(el, 20, (-0.6, 0.6), 0.05, shift=0.5)
    ch = CH.electron_magnon_channel(el, mag, 0.05, 1.0, st, T, sig, side="electron", resolve=SZ)
    _native_checks(ch, st, T, el, (0, 11, st.P // 2, st.P - 1), resolve=SZ)
    _operator_checks(None, ch, st, T)


def test_sd_magnon_side_rates():
    el, mag, T, sig = _electrons(), _magnet(), 0.1, 0.05
    st = LT.grid_states(mag, 20, (0.0, np.inf), 0.05, shift=0.0)
    ch = CH.electron_magnon_channel(el, mag, 0.05, 1.0, st, T, sig, side="magnon", resolve=SZ)
    _, GB = ch.coll.rates(T)
    ik = st.grid[2]                                    # same grid order as the boson Bands (shift 0, one band)
    assert np.array_equal(ch.rates(st), GB[ik, 0])
    assert np.max(ch.rates(st)) > 0
    _operator_checks(None, ch, st, T)


# ====================================================================== four-magnon (ferromagnet)
def _fm_states(N=16, T=0.3, window=(0.0, 1.6), sigma=0.2):
    fm = MI.FerromagnetQuartic.square(S=1.0, J=1.0, h=0.1)
    model = CH.ferromagnet_model(fm)
    return fm, model, LT.grid_states(model, N, window, sigma, shift=0.5, pad=0.0), T


def _small_patches(fm):
    return lambda k, T: CH.default_patches(fm, k, T, cut=20.0, n_q=10, n_kp=24)


def test_ferromagnet_model_spectrum():
    fm = MI.FerromagnetQuartic.square(S=1.5, J=0.7, h=0.03)
    model = CH.ferromagnet_model(fm)
    k = np.random.default_rng(1).uniform(-3, 3, (20, 2))
    assert np.allclose(np.linalg.eigvalsh(model.H(k))[:, 0], fm.eps(k), atol=1e-12)


def test_four_magnon_rates_native_and_operator_conservation():
    fm, model, st, T = _fm_states()
    pat = _small_patches(fm)
    ch = CH.FourMagnonChannel(fm, T, patches=pat)
    r = ch.rates(st)
    for i in (0, st.P // 3, st.P - 1):
        reps, inv = ch.representatives(st)
        kr = reps[inv[i]]
        assert np.isclose(r[i], fm.relaxation_rate(kr, T, *pat(kr, T)), rtol=1e-12)
        kf = st.momentum()[i]                                        # the state itself: the same up to quadrature
        assert np.isclose(r[i], fm.relaxation_rate(kf, T, *pat(kf, T)), rtol=2e-2)
    assert len(CH.point_group(fm)) == 8                              # C4v of the square lattice
    assert len(ch.representatives(st)[0]) < st.P / 4
    p = st.momentum()
    ada = CH.FourMagnonChannel(fm, T, patches=pat, sigma=0.02, adaptive=1.0)   # per-process widths
    for c in (ch, ada):
        Cp = c.process_matrix(st)
        sc = np.abs(Cp).max()
        assert np.abs(Cp - Cp.T).max() < 1e-13 * sc
        assert np.linalg.eigvalsh(Cp).min() > -1e-10 * sc
        for x in (np.ones(st.P), p[:, 0], p[:, 1]):                   # number and crystal momentum
            assert np.abs(Cp @ x).max() < 1e-11 * sc * np.abs(x).max()
        _operator_checks(None, c, st, T)
    assert not np.allclose(ada.process_matrix(st), ch.process_matrix(st))
    cal = CH.FourMagnonChannel(fm, T, operator="callaway", patches=pat)
    Cc = cal.operator(st)
    assert np.abs(Cc @ p[:, 0]).max() < 1e-10 * np.abs(Cc).max() * np.abs(p).max()


def test_four_magnon_matthiessen_fails_and_drift_limit():
    """A momentum-conserving channel with impurities + Gilbert damping: the full solution exceeds Matthiessen, decreases
    monotonically with the four-magnon strength (a PSD operator added) and tends to the drift limit."""
    fm, model, st, T = _fm_states()
    res = {"gilbert": LT.GilbertDamping(2e-3), "impurities": LT.ConstantRate(lambda E: 1e-3 * (1 + E))}
    kap = []
    base = LT.Lifetimes(st, res, T=T).conductivity(T, "heat")[0, 0]
    for scale in (1.0, 1e3, 1e5):
        ch = CH.FourMagnonChannel(fm, T, patches=_small_patches(fm), scale=scale)
        life = LT.Lifetimes(st, dict(res, **{"4m": ch}), T=T)
        kap.append((life.conductivity(T, "heat")[0, 0], life.conductivity(T, "heat", full=False)[0, 0]))
    full, rta = np.array(kap).T
    assert np.all(full > rta) and full[-1] > 100 * rta[-1]
    assert base > full[0] > full[1] > full[2]
    R = sum(c.rates(st) for c in res.values())
    drift = CH.drift_conductivity(st, R, T)[0, 0]
    assert base > (1 + 1e-6) * drift                                  # Cauchy-Schwarz: drift <= resistive-only
    assert np.isclose(full[-1], drift, rtol=1e-3)


# ====================================================================== the recipe
def test_all_channels_recipe_into_responses():
    fm, model, st, T = _fm_states(N=16)
    ph = _phonons(model.lattice, kL=0.5, kT=0.2)
    chans = CH.all_channels(model, st, T, impurities=dict(density=0.01, V0=0.5), alpha=1e-3,
                            phonons=dict(model=ph, dJ=0.3, S=1.0, bonds=SQ_BONDS, sigma=0.1, shift=0.5),
                            four_magnon=dict(fm=fm, patches=_small_patches(fm)))
    assert set(chans) == {"impurities", "gilbert", "magnon-phonon", "four-magnon"}
    life = LT.Lifetimes(st, chans, T=T)
    tot = life.total_rate()
    assert np.allclose(tot, sum(life.rates().values()))
    g = QKTGrid(model, N=16, shift=0.5)
    tau = life.on_grid(full=False)
    assert tau.shape == g.L.shape
    lin = RS.linear(g, T, "heat", "gradient", tau=tau)
    kx = lin["drude_xx_tau"] / model.lattice.cell_area
    assert np.isclose(kx, life.conductivity(T, "heat", full=False)[0, 0], rtol=1e-6)
    assert np.all(np.isfinite(life.transport_times()))
