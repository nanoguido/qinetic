"""Collisions between species (engines/interspecies.py, models/vertices.py): golden-rule rates, the linearized
two-species collision operator and the coupled (drag) response."""
import numpy as np
import pytest

from qinetic.models.lattice import Lattice
from qinetic.models.quadratic import build_quadratic
from qinetic.models.phonons import build_phonons, spring_block
from qinetic.models import vertices as V
from qinetic.engines import interspecies as IS

SZ = np.diag([0.5, -0.5])


def _lat(n):
    return Lattice(np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.zeros((n, 2)))


def _magnet(J=0.2, S=1.0, gap=0.02):
    """Square ferromagnet, w = 2 J S (2 - cos qx - cos qy) + gap, magnon spin -1."""
    return build_quadratic(_lat(1), onsite=[(0, 4 * J * S + gap)], hoppings=[(0, 0, 1, 0, -J * S), (0, 0, 0, 1, -J * S)],
                           charges={"spin": [-1]}, statistics="bose")


def _electrons(D_sd=0.05, mu=-3.0, t=1.0):
    return build_quadratic(_lat(2), onsite=[(0, -D_sd / 2), (1, D_sd / 2)],
                           hoppings=[(o, o, a, b, -t) for o in (0, 1) for a, b in ((1, 0), (0, 1))],
                           charges={"charge": [-1, -1], "sz": [0.5, -0.5]}, statistics="fermi", mu=mu)


def _phonons(lat, kL=0.04, kT=0.01, m=1.0):
    return build_phonons(lat, [m], [(0, 0, a, b, spring_block([a, b], kL=kL, kT=kT))
                                    for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))], directions="xy")


@pytest.fixture(scope="module")
def em():
    el, mag = _electrons(), _magnet()
    A, B = IS.Bands(el, 20, shift=0.5, resolve=SZ), IS.Bands(mag, 20)
    v = V.sd_exchange(el, mag, 0.05, 1.0)
    return el, mag, A, B, v, IS.Interspecies(A, B, v, sigma=0.05, adaptive=0.5, normal_only=True)


# ------------------------------------------------------------------ statistics and vertices
def test_detailed_balance_on_shell():
    for s, Ei in ((1, np.linspace(0.01, 0.5, 9)), (-1, np.linspace(-0.1, 0.1, 9))):
        assert np.abs(IS.flux_imbalance(Ei, 0.07, Ei + 0.07, 0.04, s)).max() < 1e-13
        assert np.abs(IS.flux_imbalance(Ei, 0.07, Ei + 0.09, 0.04, s)).min() > 1e-3     # off shell it does not


def test_phonon_amplitudes_are_para_unitary():
    """|coefficient of beta_q in e.u_q|^2 summed over polarizations = 1/(2 m w) per mode."""
    ph = _phonons(_lat(1), kL=0.09, kT=0.04, m=1.7)
    E, amp, v, ok = IS.diagonalize(ph, np.array([[0.3, 0.1], [-1.0, 2.0]]))
    u = (amp[:, :2, :] + amp[:, 2:, :]) / np.sqrt(2 * 1.0 * 1.7)
    assert np.allclose(np.sum(np.abs(u) ** 2, 1) * 2 * 1.7 * E, 1.0, atol=1e-12)
    assert np.all(ok)
    E0, _, _, ok0 = IS.diagonalize(ph, np.zeros((1, 2)))                   # acoustic zero modes are left out
    assert not np.any(ok0)


def test_exchange_striction_closed_form():
    mag, S, dJ = _magnet(J=0.5), 1.0, 0.7
    ph = _phonons(mag.lattice, kL=0.09, kT=0.04)
    vx = V.exchange_striction(mag, ph, dJ, S, [(0, 0, 1, 0), (0, 0, 0, 1)])
    rng = np.random.default_rng(1)
    k, q = rng.uniform(-np.pi, np.pi, (6, 2)), rng.uniform(-np.pi, np.pi, (6, 2))
    _, Ui, _, _ = IS.diagonalize(mag, k); _, Uf, _, _ = IS.diagonalize(mag, k + q)
    w, T, _, _ = IS.diagonalize(ph, q)
    g = vx(k, Ui, q, T, Uf)[:, 0, :, 0]
    u = (T[:, :2, :] + T[:, 2:, :]) / np.sqrt(2.0)                         # e.u for e = x, y (m = w0 = 1)
    ref = sum(-S * dJ * (np.exp(1j * q @ d) - 1) * (1 - np.exp(1j * k @ d)) * (1 - np.exp(-1j * (k + q) @ d))
              * u[:, i, :].T for i, d in enumerate(np.eye(2))).T
    assert np.allclose(g, ref, atol=1e-13)


def test_sd_vertex_flips_up_to_down(em):
    el, mag, A, B, v, _ = em
    k, q = A.k[:5], B.k[7:12]
    _, Ui, _, _ = IS.diagonalize(el, k, SZ); _, Uf, _, _ = IS.diagonalize(el, k + q, SZ)
    g = v(k, Ui, q, B.amp[7:12], Uf)
    assert np.allclose(np.abs(g[:, 1, 0, 0]) ** 2, 0.05 ** 2 * 1.0 / 2)    # up absorbs, ends down: J^2 S / 2
    assert np.allclose(g[:, 0, 0, 1], 0) and np.allclose(g[:, 0, 0, 0], 0) and np.allclose(g[:, 1, 0, 1], 0)


# ------------------------------------------------------------------ the collision operator
def test_operator_symmetric_psd_conserving(em):
    el, mag, A, B, v, c = em
    Cop = c.operator(0.1).toarray()
    sc = np.abs(Cop).max()
    assert np.abs(Cop - Cop.T).max() == 0.0
    assert np.linalg.eigvalsh(Cop).min() > -1e-12 * sc
    p = c.momenta()
    for x in (c.stack(1.0, None), c.stack(A.charge(SZ), B.charge(mag.species.charges["spin"])), p[:, 0], p[:, 1]):
        assert np.abs(Cop @ x).max() < 1e-13 * sc * np.abs(x).max()


def test_energy_conservation_improves_with_the_width():
    el, mag = _electrons(), _magnet()
    v = V.sd_exchange(el, mag, 0.05, 1.0)
    res = []
    for N in (24, 48):                                  # adaptive width ~ grid step: halved with the step
        c = IS.Interspecies(IS.Bands(el, N, shift=0.5, resolve=SZ), IS.Bands(mag, N), v, sigma=1e-3, adaptive=0.5,
                            normal_only=True)
        Cx, E = c.operator(0.2), c.energies()
        res.append(np.linalg.norm(Cx @ E) / (np.sqrt(Cx.multiply(Cx).sum()) * np.linalg.norm(E)))
    assert res[1] < 0.4 * res[0]                        # ~ width^2


def test_rates_are_the_diagonal(em):
    """1/tau_i = C_ii / w_i exactly for modes that only start processes (up electrons) and for the bosons."""
    el, mag, A, B, v, c = em
    T = 0.1
    GA, GB = c.rates(T)
    w, d = c.weights(T), c.operator(T).diagonal()
    assert np.allclose(d[:c.nA].reshape(-1, 2)[:, 0], (GA * A.weight(T))[:, 0], rtol=1e-12, atol=1e-14 * d.max())
    assert np.allclose(d[c.nA:], GB.ravel() * w[c.nA:], rtol=1e-12, atol=1e-14 * d.max())


def test_single_mode_rate_matches_grid(em):
    """carrier_rate_at on a grid point (fixed width) reproduces the up-electron rate of the grid operator."""
    el, mag, A, B, v, _ = em
    c = IS.Interspecies(A, B, v, sigma=0.05)
    GA, _ = c.rates(0.1)
    for ik in (3, 57, 211):
        r = IS.carrier_rate_at(el, A.k[ik], 0, B, v, 0.1, sigma=0.05, resolve=SZ)
        assert r["emission"] == 0.0
        assert np.isclose(r["absorption"], GA[ik, 0], rtol=1e-10)


def test_electron_magnon_rate_closed_form():
    """Up electron on the Fermi surface, T << gap: quasi-elastic closed form
    1/tau = (J^2 S/(2 pi v_F)) sqrt(pi T/D) sum_j e^{-(2j+1) gap/T}/sqrt(2j+1) (lattice and inelastic corrections
    of a few 1e-3 at these parameters, 1.7e-2 at T = 0.004 where q_T ~ q_min)."""
    el, mag = _electrons(), _magnet()
    J_sd, S, D, gap, T = 0.05, 1.0, 0.2, 0.02, 0.01
    kF = np.arccos((3.0 - 0.025 - 2.0) / 2.0); vF = 2 * np.sin(kF)
    B = IS.Bands(mag, 500)
    r = IS.carrier_rate_at(el, [kF, 0.0], 0, B, V.sd_exchange(el, mag, J_sd, S), T, sigma=1e-4, resolve=SZ,
                           adaptive=0.5)
    j = np.arange(200)
    ref = J_sd ** 2 * S / (2 * np.pi * vF) * np.sqrt(np.pi * T / D) * np.sum(np.exp(-(2 * j + 1) * gap / T)
                                                                             / np.sqrt(2 * j + 1))
    assert abs(r["total"] / ref - 1) < 0.02


def test_no_cherenkov_emission_below_sound_velocity():
    mag = _magnet()
    ph = _phonons(mag.lattice)
    v = V.exchange_striction(mag, ph, 0.5, 1.0, [(0, 0, 1, 0), (0, 0, 0, 1)])
    B = IS.Bands(ph, 300)
    fast = IS.carrier_rate_at(mag, (0.8, 0.0), 0, B, v, 1e-4, sigma=1e-4, adaptive=0.5)["total"]
    slow = IS.carrier_rate_at(mag, (0.2, 0.0), 0, B, v, 1e-4, sigma=1e-4, adaptive=0.5)["total"]
    assert fast > 0.01 and slow < 1e-4 * fast                               # 2 D k = 0.08 < c_T = 0.1


# ------------------------------------------------------------------ drag
def test_magnon_drag_onsager_and_limits(em):
    el, mag, A, B, v, c = em
    T = 0.1
    ch = {"charge": c.stack(-1.0, None), "heat_e": c.stack(A.E, None), "heat_m": c.stack(None, B.E)}
    names, L = IS.coupled_response(c, T, 10.0, 5.0, ch)
    M = L.reshape(6, 6)
    assert np.abs(M - M.T).max() < 1e-12 * np.abs(M).max()                  # Onsager
    i, m = names.index("charge"), names.index("heat_m")
    assert L[i, 0, m, 0] != 0.0
    lo = IS.drag_leading_order(c, T, 10.0, 5.0, -np.ones_like(A.E), B.E)
    assert abs(L[i, 0, m, 0] / lo - 1) < 0.01                               # weak coupling J_sd = 0.05
    _, L0 = IS.coupled_response(c, T, 10.0, 0.0, ch)
    assert L0[i, 0, m, 0] == 0.0                                            # magnons kept in equilibrium
    _, Lu = IS.coupled_response(c, T, 10.0, 5.0, ch, use_coupling=False)
    assert Lu[i, 0, m, 0] == 0.0                                            # no coupling, no drag


def test_drag_scales_with_coupling_squared():
    el, mag = _electrons(), _magnet()
    A, B = IS.Bands(el, 16, shift=0.5, resolve=SZ), IS.Bands(mag, 16)
    out = []
    for J in (0.01, 0.02):
        c = IS.Interspecies(A, B, V.sd_exchange(el, mag, J, 1.0), sigma=0.08)
        ch = {"charge": c.stack(-1.0, None), "heat_m": c.stack(None, B.E)}
        _, L = IS.coupled_response(c, 0.15, 10.0, 5.0, ch)
        out.append(L[0, 0, 1, 0])
    assert abs(out[1] / out[0] / 4 - 1) < 2e-3


def test_phonon_drag_on_magnons_onsager():
    mag = _magnet()
    ph = _phonons(mag.lattice, kL=0.09, kT=0.04)
    A, B = IS.Bands(mag, 16, shift=0.5), IS.Bands(ph, 16)
    c = IS.Interspecies(A, B, V.exchange_striction(mag, ph, 0.5, 1.0, [(0, 0, 1, 0), (0, 0, 0, 1)]), sigma=0.05,
                        adaptive=0.5)
    Cop = c.operator(0.2).toarray()
    assert np.linalg.eigvalsh(Cop).min() > -1e-12 * np.abs(Cop).max()
    assert np.abs(Cop @ c.stack(1.0, None)).max() < 1e-13 * np.abs(Cop).max()      # magnon number conserved
    ch = {"spin_m": c.stack(1.0, None), "heat_m": c.stack(A.E, None), "heat_ph": c.stack(None, B.E)}
    names, L = IS.coupled_response(c, 0.2, 5.0, 2.0, ch)
    M = L.reshape(6, 6)
    assert np.abs(M - M.T).max() < 1e-12 * np.abs(M).max()
    assert abs(L[0, 0, 2, 0]) > 0


def test_unsupported_bases_raise():
    from qinetic.models.quadratic import build_quadratic as bq
    afm = bq(_lat(1), onsite=[(0, 1.0)], pairings=[(0, 0, 1, 0, 0.3)], statistics="bose")
    el = _electrons()
    with pytest.raises(NotImplementedError):
        V.sd_exchange(el, afm, 0.1, 1.0)


# ====================================================================== Bogoliubov carriers: the Neel honeycomb AFM
from qinetic.inputs import config as CFG

SQ3 = np.sqrt(3.0)
R_NN = [(0, 0), (0, 1), (-1, 1)]                      # cells of the three B neighbours of A (A = (0,0), B = (0,-1))


def _afm(Bz=0.0, bdg=False, J=1.0, K=-0.01, S=1.0):
    """Neel honeycomb antiferromagnet (A up, B down), easy axis K < 0, field Bz along z; reduced basis by default."""
    cfg = {"model": {"name": "honeycomb AFM", "S": S, "bdg": bdg},
           "lattice": {"a1": [SQ3, 0.0], "a2": [SQ3 / 2, 1.5], "sites": [[0.0, 0.0], [0.0, -1.0]], "spins": [1, -1]},
           "interaction": [{"type": "heisenberg", "J": J, "shell": 1}],
           "anisotropy": {"K": K}, "field": {"Bz": Bz}}
    return CFG.model_from_config(cfg)


def _hc_phonons(lat, kL=1.5, kT=0.3, m=1.0):
    blocks = []
    for i, j, n1, n2, d, r in lat.all_bonds(2):
        if abs(r - 1.0) < 1e-9:
            blocks.append((i, j, n1, n2, spring_block(d, kL=kL, kT=kT)))
    return build_phonons(lat, [m, m], blocks, directions="xy")


def _hc_bonds():
    return [(0, 1, a, b) for a, b in R_NN]


def _afm_closed(k, Bz, J=1.0, K=-0.01, S=1.0):
    """Independent LSWT of the honeycomb AFM, H(k) = [[A0 + Bz, h], [h*, A0 - Bz]] in (a_k, b^dag_-k):
    A0 = 3JS - K(2S - 1), h = JS sum_delta e^{i k.R_delta}; w0 = sqrt(A0^2 - |h|^2), alpha: w0 + Bz (S^z = -1),
    beta: w0 - Bz (S^z = +1); u_alpha(k) = (cosh t, -e^{-i phi} sinh t), w_beta(p) = (-e^{i phi(-p)} sinh t, cosh t)
    with tanh 2t = |h|/A0, phi = arg h."""
    a1, a2 = np.array([SQ3, 0.0]), np.array([SQ3 / 2, 1.5])
    k = np.atleast_2d(k)
    h = lambda kk: J * S * sum(np.exp(1j * kk @ (n1 * a1 + n2 * a2)) for n1, n2 in R_NN)
    A0 = 3 * J * S - K * (2 * S - 1)
    hk, hm = h(k), h(-k)
    w0 = np.sqrt(A0 ** 2 - np.abs(hk) ** 2)
    t = 0.5 * np.arctanh(np.abs(hk) / A0)
    ua = np.stack([np.cosh(t), -np.exp(-1j * np.angle(hk)) * np.sinh(t)], -1)
    wb = np.stack([-np.exp(1j * np.angle(hm)) * np.sinh(t), np.cosh(t)], -1)
    return w0 + Bz, w0 - Bz, ua, wb


def test_reduced_modes_closed_form_and_spin():
    mag = _afm(Bz=0.05)
    rng = np.random.default_rng(3)
    k = rng.uniform(-2, 2, (7, 2))
    E, u, w, v, ok = IS.bogoliubov_modes(mag, k)
    Ea, Eb, ua, wb = _afm_closed(k, 0.05)
    assert np.all(ok)
    assert np.allclose(E[:, 0], Ea, atol=1e-12) and np.allclose(E[:, 1], Eb, atol=1e-12)
    eta = np.array([1.0, -1.0])                                                         # same mode up to a phase:
    assert np.allclose(np.abs(np.sum(np.conj(ua) * eta * u[:, :, 0], 1)), 1.0, atol=1e-10)   # |<ref|eta|u>| = 1
    assert np.allclose(np.abs(np.sum(np.conj(wb) * eta * w[:, :, 1], 1)), 1.0, atol=1e-10)
    assert np.allclose(u[:, :, 1], 0) and np.allclose(w[:, :, 0], 0)
    h = 1e-6                                                                            # velocities
    for a in (0, 1):
        e = np.eye(2)[a] * h
        Ep, Em = _afm_closed(k + e, 0.05), _afm_closed(k - e, 0.05)
        assert np.allclose(v[:, 0, a], (Ep[0] - Em[0]) / (2 * h), atol=1e-7)
        assert np.allclose(v[:, 1, a], (Ep[1] - Em[1]) / (2 * h), atol=1e-7)
    Bm = IS.Bands(mag, 6, shift=0.5)
    q = Bm.charge(mag.species.charges["spin"])
    assert np.allclose(q[:, 0], -1.0) and np.allclose(q[:, 1], 1.0)                     # alpha -1, beta +1


def test_nambu_doubled_matches_reduced_and_config_bdg():
    red, bdg_cfg = _afm(Bz=0.07), _afm(Bz=0.07, bdg=True)
    dbl = V.nambu_doubled(red)
    k = np.random.default_rng(4).uniform(-3, 3, (9, 2))
    E0 = np.sort(IS.bogoliubov_modes(red, k)[0], 1)
    for m in (dbl, bdg_cfg):
        E, u, w, v, ok = IS.bogoliubov_modes(m, k)
        assert np.allclose(np.sort(E, 1), E0, atol=1e-11)
        n = 2
        assert np.allclose(w[:, :n], np.conj(u[:, n:])) and np.allclose(w[:, n:], np.conj(u[:, :n]))
    assert np.array_equal(V.collinear_spins(dbl), [1, -1]) and np.array_equal(V.collinear_spins(bdg_cfg), [1, -1])


def _ref_amplitudes(k, q, ph_amp, dJ, S, Bz, kind):
    """From scratch: H_mp = S dJ sum_bonds [e.(u_B(R + R_d) - u_A(R))] c_d^dag c_d, c_d = psi_A(R) + psi_B(R + R_d)."""
    a1, a2 = np.array([SQ3, 0.0]), np.array([SQ3 / 2, 1.5])
    eps = [(ph_amp[:, 0:2, :] + ph_amp[:, 4:6, :]) / np.sqrt(2.0), (ph_amp[:, 2:4, :] + ph_amp[:, 6:8, :]) / np.sqrt(2.0)]
    M = 0.0
    for n1, n2 in R_NN:
        R = n1 * a1 + n2 * a2
        e = R + np.array([0.0, -1.0])
        U = np.exp(1j * q @ R)[:, None] * np.einsum("a,pam->pm", e, eps[1]) - np.einsum("a,pam->pm", e, eps[0])
        vd = lambda kk: np.stack([np.ones(len(kk)), np.exp(1j * kk @ R)], -1)
        if kind == "aa":                                                   # alpha(k) -> alpha(k + q)
            ui, uf = _afm_closed(k, Bz)[2], _afm_closed(k + q, Bz)[2]
            M = M + U * (np.conj(np.sum(vd(k + q) * uf, 1)) * np.sum(vd(k) * ui, 1))[:, None]
        elif kind == "bb":                                                 # beta(k) -> beta(k + q)
            wi, wf = _afm_closed(k, Bz)[3], _afm_closed(k + q, Bz)[3]
            M = M + U * (np.conj(np.sum(vd(-k) * wi, 1)) * np.sum(vd(-k - q) * wf, 1))[:, None]
        else:                                                              # alpha(k) + beta(q - k) -> phonon q
            ua, wb = _afm_closed(k, Bz)[2], _afm_closed(q - k, Bz)[3]
            M = M + U * (np.conj(np.sum(vd(k) * ua, 1)) * np.sum(vd(k - q) * wb, 1))[:, None]
    return S * dJ * M


def test_afm_exchange_striction_closed_form():
    Bz, dJ, S = 0.05, 0.3, 1.0
    mag = _afm(Bz=Bz)
    ph = _hc_phonons(mag.lattice)
    vx = V.exchange_striction(mag, ph, dJ, S, _hc_bonds())
    rng = np.random.default_rng(5)
    k, q = rng.uniform(-2, 2, (6, 2)), rng.uniform(-2, 2, (6, 2))
    _, T, _, _ = IS.diagonalize(ph, q)
    Ei, ui, wi, _, _ = IS.bogoliubov_modes(mag, k)
    Ef, uf, wf, _, _ = IS.bogoliubov_modes(mag, k + q)
    M = IS._scatter_amplitude(vx, k, k + q, q, T, ui, wi, uf, wf)
    assert np.allclose(np.abs(M[:, 0, :, 0]) ** 2, np.abs(_ref_amplitudes(k, q, T, dJ, S, Bz, "aa")) ** 2, atol=1e-12)
    assert np.allclose(np.abs(M[:, 1, :, 1]) ** 2, np.abs(_ref_amplitudes(k, q, T, dJ, S, Bz, "bb")) ** 2, atol=1e-12)
    assert np.allclose(M[:, 0, :, 1], 0, atol=1e-13) and np.allclose(M[:, 1, :, 0], 0, atol=1e-13)   # S^z
    Ez, uz, wz, _, _ = IS.bogoliubov_modes(mag, q - k)
    P = IS._pair_amplitude(vx, k, q - k, q, T, ui, wi, uz, wz)
    assert np.allclose(np.abs(P[:, 0, :, 1]) ** 2, np.abs(_ref_amplitudes(k, q, T, dJ, S, Bz, "ab")) ** 2, atol=1e-12)
    assert np.allclose(P[:, 0, :, 0], 0, atol=1e-13) and np.allclose(P[:, 1, :, 1], 0, atol=1e-13)
    assert np.max(np.abs(P[:, 0, :, 1])) > 1e-3                         # anomalous part is there


def test_ferromagnet_in_bdg_form_reproduces_number_conserving_rates():
    """A ferromagnet written in the BdG basis (no anomalous terms) gives the rates of the number-conserving path."""
    mag = _magnet()
    from qinetic.models.quadratic import build_quadratic as bq
    magb = bq(_lat(1), onsite=[(0, 4 * 0.2 + 0.02)], hoppings=[(0, 0, 1, 0, -0.2), (0, 0, 0, 1, -0.2)],
              pairings=[(0, 0, 0, 0, 0.0)], charges={"spin": [-1]}, statistics="bose")
    assert magb.bdg
    ph = _phonons(mag.lattice)
    B = IS.Bands(ph, 60)
    # absorption: identical factors; emission: n(E_Y) (Bogoliubov path, as the grid operator) vs n(E_X - w) (old path),
    # equal on shell only, so the totals are compared at T -> 0 where n -> 0 (spontaneous emission)
    out = []
    for m in (mag, magb):
        v = V.exchange_striction(m, ph, 0.5, 1.0, [(0, 0, 1, 0), (0, 0, 0, 1)])
        out.append([IS.carrier_rate_at(m, (0.8, 0.0), 0, B, v, T, sigma=0.01) for T in (0.1, 0.0012)])
    assert abs(out[1][0]["absorption"] / out[0][0]["absorption"] - 1) < 1e-10
    assert abs(out[1][1]["total"] / out[0][1]["total"] - 1) < 1e-6
    assert out[1][0]["pair"] < 1e-20 * out[0][0]["total"]


def test_afm_rates_reduced_equal_bdg_basis():
    Bz = 0.06
    red = _afm(Bz=Bz)
    dbl = V.nambu_doubled(red)
    ph = _hc_phonons(red.lattice)
    B = IS.Bands(ph, 40)
    out = []
    for m in (red, dbl):
        v = V.exchange_striction(m, ph, 0.3, 1.0, _hc_bonds())
        out.append([IS.carrier_rate_at(m, (0.5, 0.2), b, B, v, 0.4, sigma=0.03) for b in (0, 1)])
    for b in (0, 1):                                       # band 0 = alpha (higher with Bz > 0), band 1 = beta
        for key in ("absorption", "emission", "pair"):
            assert np.isclose(out[0][b][key], out[1][b][key], rtol=1e-9, atol=1e-14)
    assert out[0][0]["total"] > 0 and out[0][1]["total"] > 0 and out[0][0]["pair"] > 0


def test_pt_symmetry_equal_branch_rates_at_zero_field():
    """PT of the Neel honeycomb AFM maps alpha(k) to beta(k): equal rates at Bz = 0 (not at Bz != 0)."""
    ph = _hc_phonons(_afm().lattice)
    B = IS.Bands(ph, 36)
    for Bz, equal in ((0.0, True), (0.08, False)):
        mag = _afm(Bz=Bz)
        v = V.exchange_striction(mag, ph, 0.3, 1.0, _hc_bonds())
        ra, rb = (IS.carrier_rate_at(mag, (0.7, -0.4), b, B, v, 0.3, sigma=0.03)["total"] for b in (0, 1))
        assert np.isclose(ra, rb, rtol=1e-9) == equal


@pytest.fixture(scope="module")
def afm_ph():
    mag = _afm(Bz=0.05)
    ph = _hc_phonons(mag.lattice)
    A, B = IS.Bands(mag, 12, shift=0.5), IS.Bands(ph, 12)
    v = V.exchange_striction(mag, ph, 0.3, 1.0, _hc_bonds())
    return mag, ph, A, B, v


def test_afm_phonon_operator_symmetric_psd_conserving(afm_ph):
    mag, ph, A, B, v = afm_ph
    c = IS.Interspecies(A, B, v, sigma=0.08, normal_only=True)
    assert c.n_processes > 0 and c.n_pairs > 0
    Cop = c.operator(0.4).toarray()
    sc = np.abs(Cop).max()
    assert np.abs(Cop - Cop.T).max() < 1e-15 * sc                       # duplicates summed in another order
    assert np.linalg.eigvalsh(Cop).min() > -1e-12 * sc
    p = c.momenta()
    spin = c.stack(A.charge(mag.species.charges["spin"]), None)          # phonons carry no S^z
    for x in (spin, p[:, 0], p[:, 1]):
        assert np.abs(Cop @ x).max() < 1e-12 * sc * np.abs(x).max()
    assert np.abs(Cop @ c.stack(1.0, None)).max() > 1e-6 * sc             # pairs change the magnon number
    GA, GB = c.rates(0.4)
    w, d = c.weights(0.4), Cop.diagonal()
    # phonons that take part only as the absorbed partner of a scattering: 1/tau = C_mm / w_m exactly (a phonon made
    # by a pair process has the on-shell energy E_Y + E_Z in P but its own w_m in the weight: equal up to the width)
    only = np.setdiff1d(np.arange(c.nB), c.pm)
    assert np.allclose(d[c.nA + only], GB.ravel()[only] * w[c.nA + only], rtol=1e-10, atol=1e-14 * d.max())


def test_afm_grid_rates_match_rate_at(afm_ph):
    """All-process grid rates (scattering + pairs) = carrier_rate_at at grid points (fixed width, all processes)."""
    mag, ph, A, B, v = afm_ph
    c = IS.Interspecies(A, B, v, sigma=0.08)
    GA, _ = c.rates(0.4)
    for ik in (5, 40, 97):
        for b in (0, 1):
            r = IS.carrier_rate_at(mag, A.k[ik], b, B, v, 0.4, sigma=0.08)
            assert np.isclose(r["total"], GA[ik, b], rtol=1e-9)


def test_afm_phonon_drag_onsager_and_leading_order(afm_ph):
    mag, ph, A, B, v = afm_ph
    c = IS.Interspecies(A, B, v, sigma=0.08, normal_only=True)
    T = 0.4
    ch = {"spin_m": c.stack(A.charge(mag.species.charges["spin"]), None), "heat_m": c.stack(A.E, None),
          "heat_ph": c.stack(None, B.E)}
    names, L = IS.coupled_response(c, T, 50.0, 50.0, ch)
    M = L.reshape(6, 6)
    assert np.abs(M - M.T).max() < 1e-12 * np.abs(M).max()
    weak = IS.Interspecies(A, B, V.exchange_striction(mag, ph, 0.003, 1.0, _hc_bonds()), sigma=0.08,
                           normal_only=True)                           # weak coupling: tau Gamma << 1
    _, Lw = IS.coupled_response(weak, T, 50.0, 50.0, {k: weak.stack(*_split(x, c)) for k, x in ch.items()})
    lo = IS.drag_leading_order(weak, T, 50.0, 50.0, A.E, B.E)
    assert abs(Lw[1, 0, 2, 0] / lo - 1) < 0.01
    _, Lc = IS.coupled_response(c, T, 50.0, 50.0, ch, solver="cg", tol=1e-13)
    assert np.allclose(Lc, L, rtol=1e-8, atol=1e-12 * np.abs(L).max())


def _split(x, c):
    return x[:c.nA].reshape(c.A.Nk, c.A.nb), x[c.nA:].reshape(c.B.Nk, c.B.nb)


def _hc_electrons(t=10.0, D=0.5, mu=-28.0):
    """Honeycomb electrons (A up, B up, A dn, B dn) in the staggered exchange field of the Neel order: -D/2 for a
    spin parallel to the local moment (A up), +D/2 antiparallel."""
    lat = Lattice(np.array([SQ3, 0.0]), np.array([SQ3 / 2, 1.5]), np.array([[0.0, 0.0], [0.0, -1.0]] * 2))
    hop = [(o, o + 1, a, b, -t) for o in (0, 2) for a, b in R_NN]
    return build_quadratic(lat, onsite=[(0, -D / 2), (1, D / 2), (2, D / 2), (3, -D / 2)], hoppings=hop,
                           charges={"charge": [-1] * 4, "sz": [0.5, 0.5, -0.5, -0.5]}, statistics="fermi", mu=mu)


SZ4 = np.diag([0.5, 0.5, -0.5, -0.5])


def test_sd_exchange_afm_spin_selection_and_conservation():
    el, red = _hc_electrons(), _afm(Bz=0.05)
    mag = V.nambu_doubled(red)
    v = V.sd_exchange(el, mag, 0.2, 1.0, pairs=((0, 2, 0), (1, 3, 1)))
    A, B = IS.Bands(el, 18, shift=0.5, resolve=SZ4), IS.Bands(mag, 18)
    sA, sB = A.charge(SZ4), B.charge(mag.species.charges["spin"])
    assert np.allclose(np.sort(sB, 1), [[-1, 1]] * len(sB), atol=1e-9)
    c = IS.Interspecies(A, B, v, sigma=0.3, normal_only=True)
    assert c.n_processes > 0
    ds = sA.ravel()[c.fa] - sA.ravel()[c.ia] - sB.ravel()[c.mb]               # S^z balance of every process
    # every process with a non-round-off weight conserves S^z (amplitudes of forbidden channels are ~1e-17)
    assert np.sum(c.W * np.abs(ds)) < 1e-12 * np.sum(c.W)
    assert np.abs(ds[c.W > 1e-20 * c.W.max()]).max() < 1e-9
    absorbed = sB.ravel()[c.mb]
    assert np.any(absorbed < 0) and np.any(absorbed > 0)                     # both magnon branches scatter
    Cop = c.operator(1.0)
    x = c.stack(sA, sB)
    assert np.abs(Cop @ x).max() < 1e-12 * abs(Cop).max() * np.abs(x).max()


def test_energy_window_prefilter(em):
    el, mag, A, B, v, c = em
    full = c.operator(0.1).toarray()
    wide = IS.Interspecies(A, B, v, sigma=0.05, adaptive=0.5, normal_only=True, window=(-1e9, 1e9))
    assert wide.n_processes == c.n_processes
    assert np.abs(wide.operator(0.1).toarray() - full).max() < 1e-14 * np.abs(full).max()
    T = 0.1
    nar = IS.Interspecies(A, B, v, sigma=0.05, adaptive=0.5, normal_only=True, window=(-25 * T, 25 * T),
                          boson_max=40 * T)
    assert nar.n_processes < 0.5 * c.n_processes
    ch = lambda cc: {"charge": cc.stack(-1.0, None), "heat_m": cc.stack(None, B.E)}
    _, Lf = IS.coupled_response(c, T, 10.0, 5.0, ch(c))
    _, Ln = IS.coupled_response(nar, T, 10.0, 5.0, ch(nar))
    assert np.allclose(Ln, Lf, rtol=1e-6, atol=1e-9 * np.abs(Lf).max())
