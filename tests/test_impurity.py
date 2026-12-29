"""Impurity scattering (engines/impurity.py) and microscopic lifetimes (engines/lifetimes.py): Born rates, transport
times from the linearized Boltzmann equation, coordinate shift, side jump, anomalous distribution and skew scattering,
against the massive-Dirac closed forms of Sinitsyn et al., PRB 75, 045315 (2007); lattice fermions and magnons."""
import numpy as np
import pytest

from qinetic.engines import impurity as IM
from qinetic.engines import lifetimes as LT
from qinetic.engines.kinetic import QKTGrid
from qinetic.engines import responses as RS
from qinetic.models.lattice import Lattice
from qinetic.models.quadratic import build_quadratic
from qinetic.inputs import config as C

DELTA, NV2, NV3 = 0.3, 0.02, 0.004


def _dirac_shell(E, Delta=DELTA, n_phi=96, band=None):
    H, dH = IM.dirac_hamiltonian(1.0, Delta)
    band = (1 if E > 0 else 0) if band is None else band
    return IM.shell(H, E, band, n_phi=n_phi, dH=dH, k_max=10 * abs(E) + 1)


def _channel(nV2=NV2, nV3=NV3, density=0.5):
    return IM.ImpurityChannel(np.eye(2), density, np.sqrt(nV2 / density), np.cbrt(nV3 / density))


@pytest.mark.parametrize("E", [0.35, 0.6, 1.5, -0.8])
def test_dirac_rates_and_hall_parts(E):
    st = _dirac_shell(E)
    ch = _channel()
    ref = IM.dirac_closed_forms(E, DELTA, 1.0, NV2, NV3)
    rates = ch.rates(st)
    assert np.allclose(rates, ref["inv_tau"], rtol=1e-10)
    tr = IM.ImpurityTransport(st, [ch])
    assert np.allclose(tr.transport_times(), ref["tau_tr"], rtol=1e-7)
    t = tr.tensors()
    assert np.isclose(t["drude"][0, 0], ref["sigma_xx"], rtol=1e-7)
    assert np.isclose(t["drude"][1, 1], ref["sigma_xx"], rtol=1e-7)
    for ours, theirs in (("side_jump", "sj"), ("adist", "adist"), ("skew3", "sk3"), ("skew4", "sk4")):
        assert np.isclose(t["hall"][ours], ref[theirs], rtol=1e-6, atol=1e-12), (ours, t["hall"][ours], ref[theirs])


def test_fourth_order_rate_closed_form():
    """omega^(4a) = 3 pi Delta k^2 (n V0^2)^2 sin(phi - phi') / 4 E^3 (Eq. 71); (a + b) is 2/3, (c) 1/3 of it."""
    E = 0.7
    st = _dirac_shell(E, n_phi=64)
    om, parts = IM.skew_rates_fourth(st, [_channel()], parts=True)
    phi = np.arctan2(st.k[:, 1], st.k[:, 0])
    k2 = E ** 2 - DELTA ** 2
    ref = 3 * np.pi * DELTA * k2 * NV2 ** 2 / (4 * E ** 3) * np.sin(phi[:, None] - phi[None, :])
    assert np.allclose(om, ref, atol=1e-12 * np.max(np.abs(ref)) + 1e-14)
    assert np.allclose(parts["ab"], 2 * ref / 3, atol=1e-12)
    assert np.allclose(parts["c"], ref / 3, atol=1e-12)
    om3 = IM.skew_rates_third(st, [_channel()])
    ref3 = (2 * np.pi) ** 2 * NV3 * (E / (2 * np.pi)) * k2 * DELTA / (4 * E ** 3) * np.sin(phi[:, None] - phi[None, :])
    assert np.allclose(om3, ref3, atol=1e-12)


def test_dirac_scaling_with_concentration():
    """Side jump, anomalous distribution and Gaussian skew are independent of n_i; V1^3 skew ~ 1/n_i, sigma_xx ~ 1/n_i."""
    st = _dirac_shell(0.6)
    a = IM.hall(st, [_channel(NV2, NV3)])
    b = IM.hall(st, [_channel(2 * NV2, 2 * NV3)])
    for key in ("side_jump", "adist", "skew4"):
        assert np.isclose(a["hall"][key], b["hall"][key], rtol=1e-8)
    assert np.isclose(a["hall"]["skew3"], 2 * b["hall"]["skew3"], rtol=1e-8)
    assert np.isclose(a["drude"][0, 0], 2 * b["drude"][0, 0], rtol=1e-8)


def test_intrinsic_fermi_sea():
    H, dH = IM.dirac_hamiltonian(1.0, DELTA)
    for mu, ref in ((0.6, -DELTA / (4 * np.pi * 0.6)), (0.1, -1 / (4 * np.pi))):
        got = IM.fermi_sea_hall(H, mu, dH, n_phi=8, n_r=400, scale=DELTA)
        assert np.isclose(got, ref, rtol=1e-6), (mu, got, ref)


def test_coordinate_shift_gauge_invariance_and_antisymmetry():
    st = _dirac_shell(0.6, n_phi=24)
    ch = _channel()
    dr = IM.coordinate_shift(st, ch)
    rng = np.random.default_rng(1)
    ph = np.exp(1j * rng.uniform(0, 2 * np.pi, st.P))
    st2 = LT.States(st.k, st.band, st.E, st.v, st.u * ph[:, None], st.w * ph[:, None, None], st.R, st.r, st.m,
                    mode="shell", energy=st.energy)
    dr2 = IM.coordinate_shift(st2, ch)
    ok = np.isfinite(dr)
    assert np.allclose(dr[ok], dr2[ok], atol=1e-10)
    assert np.allclose(dr[ok], -np.swapaxes(dr, 1, 2)[ok], atol=1e-10)
    # side-jump velocity of the Dirac model: n V0^2 Delta k / (2 E^2) z x k_hat (v = 1)
    vsj = IM.side_jump_velocity(st, [ch])
    k = np.linalg.norm(st.k[0])
    zxk = np.c_[-st.k[:, 1], st.k[:, 0]] / k
    assert np.allclose(vsj, NV2 * DELTA * k / (2 * 0.6 ** 2) * zxk, atol=1e-10)


def test_lifetimes_matthiessen_and_constant_rate():
    st = _dirac_shell(0.6)
    gam = 0.01
    life = LT.Lifetimes(st, {"imp": _channel(), "gilbert": LT.ConstantRate(gam)})
    r = life.rates()
    assert np.allclose(life.total_rate(), r["imp"] + gam)
    ref = IM.dirac_closed_forms(0.6, DELTA, 1.0, NV2)
    # isotropic: the full solution is tau_tr of the summed operator, 1/(1/tau_tr + gamma)
    assert np.allclose(life.transport_times(), 1 / (1 / ref["tau_tr"] + gam), rtol=1e-7)
    only = LT.Lifetimes(st, [LT.ConstantRate(gam)])
    assert np.allclose(only.transport_times(), 1 / gam, rtol=1e-6)
    assert np.allclose(only.transport_times(full=False), 1 / gam)


def _qwz(M=0.2, mu=0.45):
    """Qi-Wu-Zhang model, a massive Dirac cone at Gamma with mass M (velocity 1)."""
    lat = Lattice(np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.zeros((2, 2)))
    hop = [(0, 0, 1, 0, -0.5), (1, 1, 1, 0, 0.5), (0, 0, 0, 1, -0.5), (1, 1, 0, 1, 0.5),
           (0, 1, 1, 0, -0.5j), (1, 0, 1, 0, -0.5j), (0, 1, 0, 1, -0.5), (1, 0, 0, 1, 0.5)]
    return build_quadratic(lat, onsite=[(0, M + 2.0), (1, -M - 2.0)], hoppings=hop, charges={"charge": [1, 1]},
                           statistics="fermi", mu=mu)


def test_qwz_near_gamma_is_dirac():
    """The lattice shell of the QWZ model near Gamma: H = sin kx sx + sin ky sy + (M + 2 - cos kx - cos ky) sz
    (checked through the Bloch matrix) and, near Gamma, the Dirac closed forms with the local mass
    Delta(k_F) = M + 2 - cos kx - cos ky on the Fermi line (the Hall parts depend on E and Delta only; near the band
    edge they are very sensitive to Delta, since v^2 k^2 = E^2 - Delta^2).  The remaining deviation is O(M): for the
    Gaussian skew 3.0 %, 1.0 %, 0.30 % at M = 0.03, 0.01, 0.003 (E = 4M/3); side jump 0.56 %, 0.19 %, 0.058 %."""
    model = _qwz(M=0.2, mu=0.0)
    k = np.array([[0.3, -0.2]])
    Hk = model.H(k)[0]
    ref = np.array([[0.2 + 2 - np.cos(0.3) - np.cos(-0.2), np.sin(0.3) - 1j * np.sin(-0.2)],
                    [np.sin(0.3) + 1j * np.sin(-0.2), -(0.2 + 2 - np.cos(0.3) - np.cos(-0.2))]])
    assert np.allclose(Hk, ref)
    model = _qwz(M=0.01, mu=0.0)
    E = 0.04 / 3
    st = LT.model_shell(model, E, 1, n_phi=96, k_max=0.5)
    t = IM.hall(st, [IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(NV2), 0.0)])
    Dloc = float(np.mean(0.01 + 2 - np.cos(st.k[:, 0]) - np.cos(st.k[:, 1])))
    d = IM.dirac_closed_forms(E, Dloc, 1.0, NV2)
    for ours, theirs in (("side_jump", "sj"), ("adist", "adist"), ("skew4", "sk4")):
        assert np.isclose(t["hall"][ours], d[theirs], rtol=0.02), (ours, t["hall"][ours], d[theirs])


@pytest.mark.slow
def test_grid_mode_agrees_with_shell():
    """Thermal grid mode (Gaussian delta, -df0/dE) on the QWZ lattice against the exact shell at the Fermi level.
    Convergence (E_F - Delta = 0.2): N = 400, sigma = 0.03: 1.2 %; N = 600, sigma = 0.02: 0.5 %; N = 900, sigma =
    0.013: 0.3 % (the partners within cutoff sigma of the thermal window must be kept: grid_states pads it)."""
    mu = 0.4
    model = _qwz(M=0.2, mu=mu)
    ch = [IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(NV2), np.cbrt(NV3))]
    sh = IM.hall(LT.model_shell(model, 0.0, 1, n_phi=128, k_max=1.5), ch)
    T = 0.004
    st = LT.grid_states(model, 600, (-8 * T, 8 * T), sigma=0.02)
    gr = IM.hall(st, ch, T=T)
    for key in ("side_jump", "adist", "skew3", "skew4"):
        assert np.isclose(gr["hall"][key], sh["hall"][key], rtol=0.01), (key, gr["hall"][key], sh["hall"][key])
    assert np.isclose(gr["drude"][0, 0], sh["drude"][0, 0], rtol=0.01)


def _honeycomb_magnets():
    cfg = {"model": {"name": "honeycomb FM", "S": 1.0},
           "lattice": {"a1": [1.7320508075688772, 0.0], "a2": [-0.8660254037844386, 1.5],
                       "sites": [[0.0, 0.0], [0.0, -1.0]], "names": ["A", "B"], "spins": [1, 1]},
           "interaction": [{"type": "heisenberg", "J": -1.0, "shell": 1}, {"type": "dmi", "D": 0.1, "shell": 2}],
           "anisotropy": {"K": -0.05}, "field": {"Bz": 0.0}}
    return C.model_from_config(cfg)


def test_drude_tensor_constant_tau_matches_responses():
    model = _honeycomb_magnets()
    g = QKTGrid(model, N=24)
    T, tau = 0.8, 3.0
    ref = RS.linear(g, T, "heat", "gradient")["drude_xx"] * tau
    ours = LT.drude_tensor(g, T, tau, "heat") * model.lattice.cell_area
    assert np.isclose(ours[0, 0], ref, rtol=1e-8)
    assert np.isclose(ours[0, 0], ours[1, 1], rtol=1e-8)
    arr = np.full(g.L.shape, tau)
    assert np.allclose(LT.drude_tensor(g, T, arr, "heat"), LT.drude_tensor(g, T, lambda k, E: tau + 0 * E, "heat"))


def test_magnon_tau_on_grid():
    """tau_n(k) on the QKTGrid points reproduces the relaxation-time conductivity of the same states; kappa_xx of
    site impurities: C3 isotropic and proportional to 1/n_i (their extrinsic Hall parts vanish, see
    test_rank_one_impurities_have_no_skew; the star defect test covers the Hall parts)."""
    model = _honeycomb_magnets()
    T, N, sig = 0.6, 18, 0.25
    window = (0.0, 12 * T)
    ch = IM.site_impurities(model, 0.05, 0.4, 0.4)
    tau = IM.tau_on_grid(model, N, ch, window, sig, full=False)
    g = QKTGrid(model, N=N)
    st = LT.grid_states(model, N, window, sig)
    life = LT.Lifetimes(st, ch)
    assert np.allclose(LT.drude_tensor(g, T, tau, "heat"), life.conductivity(T, "heat", full=False), rtol=1e-8)
    a = IM.ImpurityTransport(st, ch).tensors(T, "heat")
    ch2 = IM.site_impurities(model, 0.1, 0.4, 0.4)
    b = IM.ImpurityTransport(st, ch2).tensors(T, "heat")
    assert np.isclose(a["drude"][0, 0], a["drude"][1, 1], rtol=1e-6)
    assert abs(a["drude"][0, 1]) < 1e-6 * a["drude"][0, 0]
    assert np.isclose(a["drude"][0, 0], 2 * b["drude"][0, 0], rtol=1e-6)


def _honeycomb_with_B(B):
    cfg = {"model": {"name": "honeycomb FM", "S": 1.0},
           "lattice": {"a1": [1.7320508075688772, 0.0], "a2": [-0.8660254037844386, 1.5],
                       "sites": [[0.0, 0.0], B], "names": ["A", "B"], "spins": [1, 1]},
           "interaction": [{"type": "heisenberg", "J": -1.0, "shell": 1}, {"type": "dmi", "D": 0.2, "shell": 2}],
           "anisotropy": {"K": -0.1}, "field": {"Bz": 0.0}}
    return C.model_from_config(cfg)


def test_cluster_offsets_equal_a_redefined_cell():
    """A bond defect between A (cell 0) and B (cell a2) equals the intracell bond of the same crystal described with
    B moved to the cell a2: same Born rates, side jump and skew Hall parts (the offsets are a change of unit cell)."""
    m1 = _honeycomb_with_B([0.0, -1.0])
    m2 = _honeycomb_with_B([-0.8660254037844386, 0.5])                 # B + a2
    U = np.array([[2.0, -1.0], [-1.0, 2.0]])
    T, N, sig = 0.7, 15, 0.3
    out = []
    for model, cells in ((m1, [(0, 0), (0, 1)]), (m2, [(0, 0), (0, 0)])):
        ch = [IM.cluster_impurity(model, U, cells, 0.05, 0.3, 0.3)]
        st = LT.grid_states(model, N, (0.0, np.inf), sig)
        out.append(IM.ImpurityTransport(st, ch).tensors(T, "heat"))
    a, b = out
    for key in ("drude", "side_jump", "adist", "skew3", "skew4"):
        assert np.allclose(a[key], b[key], rtol=1e-8, atol=1e-12 * abs(a["drude"][0, 0])), key
    assert abs(a["hall"]["skew4"]) > 1e-10 * a["drude"][0, 0]           # rank-2 profile: a nonzero skew


def test_rank_one_impurities_have_no_skew():
    """A single-orbital impurity: factorized T matrix, |T_ll'|^2 symmetric, so omega^(3a) = 0 (and omega^(4a) of one
    channel = 0)."""
    model = _honeycomb_with_B([0.0, -1.0])
    st = LT.grid_states(model, 12, (0.0, np.inf), 0.3)
    ch = IM.site_impurities(model, 0.05, 0.3, 0.3)
    for c in ch:
        assert np.max(np.abs(IM.skew_rates_third(st, [c]))) < 1e-13
        assert np.max(np.abs(IM.skew_rates_fourth(st, [c]))) < 1e-13


def test_side_jump_adds_over_channels_and_c3():
    """v^sj of several channels is the sum of the single-channel ones; three bond orientations (C3) give an isotropic
    side-jump tensor."""
    model = _honeycomb_with_B([0.0, -1.0])
    st = LT.grid_states(model, 15, (0.0, np.inf), 0.3)
    U = np.array([[2.0, -1.0], [-1.0, 2.0]])
    chs = [IM.cluster_impurity(model, U, c, 0.02, 0.5, 0.5) for c in ([(0, 0), (0, 0)], [(0, 0), (1, 1)],
                                                                       [(0, 0), (0, 1)])]
    tot = IM.side_jump_velocity(st, chs)
    assert np.allclose(tot, sum(IM.side_jump_velocity(st, [c]) for c in chs), atol=1e-14)
    t = IM.ImpurityTransport(st, chs).tensors(0.7, "heat")
    for key in ("side_jump", "adist", "skew3", "skew4"):
        L = t[key]
        scale = abs(t["drude"][0, 0]) * 1e-10
        assert abs(L[0, 0] - L[1, 1]) < scale and abs(L[0, 1] + L[1, 0]) < scale, (key, L)


def _star(model, density, V0, V1, kappa=1.0):
    """Defect on a site A and its three B neighbours (honeycomb, B at [0, -1]): changed exchange on the three bonds
    plus kappa on the centre, U = sum_bonds [[1, -1], [-1, 1]] + kappa e_A e_A^T (C3 symmetric, rank 4)."""
    U = np.array([[3.0 + kappa, -1, -1, -1], [-1, 1, 0, 0], [-1, 0, 1, 0], [-1, 0, 0, 1]])
    return IM.cluster_impurity(model, U, [(0, 0), (0, 0), (1, 1), (0, 1)], density, V0, V1, "star",
                               orbitals=[0, 1, 1, 1])


def test_repeated_orbitals_contract_to_the_cell_profile():
    """Cluster sites on the same orbital and cell add up: orbitals [A, A, B] with U3 equals the cell profile
    U2[o, o'] = sum of U3 over the sites of o, o' (rates, side jump and both skew orders)."""
    model = _honeycomb_with_B([0.0, -1.0])
    st = LT.grid_states(model, 12, (0.0, np.inf), 0.3)
    U3 = np.array([[1.0, 0.4, -0.7], [0.4, 0.3, 0.2 + 0.5j], [-0.7, 0.2 - 0.5j, 1.5]])
    U2 = np.array([[U3[0, 0] + 2 * U3[0, 1] + U3[1, 1], U3[0, 2] + U3[1, 2]],
                   [U3[2, 0] + U3[2, 1], U3[2, 2]]])
    a = IM.ImpurityTransport(st, [IM.cluster_impurity(model, U3, [(0, 0)] * 3, 0.05, 0.3, 0.3,
                                                      orbitals=[0, 0, 1])]).tensors(0.7, "heat")
    b = IM.ImpurityTransport(st, [IM.cluster_impurity(model, U2, [(0, 0)] * 2, 0.05, 0.3, 0.3)]).tensors(0.7, "heat")
    for key in ("drude", "side_jump", "adist", "skew3", "skew4"):
        assert np.allclose(a[key], b[key], rtol=1e-9, atol=1e-12 * abs(a["drude"][0, 0])), (key, a[key] - b[key])


def test_star_defect_c3_and_concentration_scaling():
    """The C3-symmetric star defect: isotropic tensors, all extrinsic Hall parts nonzero; side jump, anomalous
    distribution and Gaussian skew independent of n_i, the V1^3 skew and kappa_xx proportional to 1/n_i.  (A single
    bond has a third-order skew rate without a C3-invariant part: the three orientations cancel exactly.)"""
    model = _honeycomb_with_B([0.0, -1.0])
    st = LT.grid_states(model, 15, (0.0, np.inf), 0.3)
    T = 0.7
    a = IM.ImpurityTransport(st, [_star(model, 0.02, 0.5, 0.5)]).tensors(T, "heat")
    b = IM.ImpurityTransport(st, [_star(model, 0.04, 0.5, 0.5)]).tensors(T, "heat")
    scale = a["drude"][0, 0]
    for key in ("drude", "side_jump", "adist", "skew3", "skew4"):
        L = a[key]
        assert abs(L[0, 0] - L[1, 1]) < 1e-10 * scale and abs(L[0, 1] + L[1, 0]) < 1e-10 * scale, (key, L)
    for key in ("side_jump", "adist", "skew3", "skew4"):
        assert abs(a["hall"][key]) > 1e-5 * scale, key
    for key in ("side_jump", "adist", "skew4"):
        assert np.isclose(a["hall"][key], b["hall"][key], rtol=1e-6)
    assert np.isclose(a["hall"]["skew3"], 2 * b["hall"]["skew3"], rtol=1e-6)
    assert np.isclose(a["drude"][0, 0], 2 * b["drude"][0, 0], rtol=1e-6)


# ---------------------------------------------------------------- Bogoliubov magnons: extrinsic Hall parts
def _fm_cfg(bdg):
    return {"model": {"name": "honeycomb FM", "S": 1.0, "bdg": bdg},
            "lattice": {"a1": [1.7320508075688772, 0.0], "a2": [-0.8660254037844386, 1.5],
                        "sites": [[0.0, 0.0], [0.0, -1.0]], "names": ["A", "B"], "spins": [1, 1]},
            "interaction": [{"type": "heisenberg", "J": -1.0, "shell": 1}, {"type": "dmi", "D": 0.2, "shell": 2}],
            "anisotropy": {"K": -0.1}, "field": {"Bz": 0.0}}


def _afm(bdg=False, D=0.3, K=-0.1):
    """Neel antiferromagnet on the honeycomb lattice (examples/afm_honeycomb.toml, PT symmetric)."""
    cfg = {"model": {"name": "Neel AFM", "S": 1.0, "bdg": bdg},
           "lattice": {"a1": [1.7320508075688772, 0.0], "a2": [0.8660254037844386, 1.5],
                       "sites": [[0.0, 0.0], [0.0, -1.0]], "names": ["A", "B"], "spins": [1, -1]},
           "interaction": [{"type": "heisenberg", "J": 1.0, "shell": 1}, {"type": "dmi", "D": D, "shell": 2}],
           "anisotropy": {"K": K}, "field": {"Bz": 0.0}}
    return C.model_from_config(cfg)


# AFM star defect (changed exchange on the three bonds of a site + kappa on the centre), reduced basis (a, b^dag):
# a bond dJ S_A.S_B = dJ S (a^dag a + b^dag b + a b + a^dag b^dag) + const -> profile [[1, 1], [1, 1]] (all S^z
# conserving).  Centre A: neighbours B in the cells (0,0), (0,1), (-1,1); centre B: A in (0,0), (0,-1), (1,-1).
_U_STAR = np.array([[3.7, 1, 1, 1], [1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1]], float)


def _afm_star(model, centre, density, V0, V1):
    if centre == "A":
        return IM.cluster_impurity(model, _U_STAR, [(0, 0), (0, 0), (0, 1), (-1, 1)], density, V0, V1, "star A",
                                   orbitals=[0, 1, 1, 1])
    return IM.cluster_impurity(model, _U_STAR, [(0, 0), (0, 0), (0, -1), (1, -1)], density, V0, V1, "star B",
                               orbitals=[1, 0, 0, 0])


def test_ferromagnet_in_bdg_form_equals_number_conserving():
    """A ferromagnet written in the BdG basis (metric diag(1, 1, -1, -1)): its hole columns are never connected to
    the magnons by a BdG-form profile diag(M, M^T), so every extrinsic part equals the number-conserving result."""
    T, N, sig = 0.7, 12, 0.3
    nc, bd = C.model_from_config(_fm_cfg(False)), C.model_from_config(_fm_cfg(True))
    assert bd.bdg and not nc.bdg
    M = np.array([[1.6, -1.0 + 0.3j], [-1.0 - 0.3j, 1.0]])
    ch_nc = IM.site_impurities(nc, 0.03, 0.4, 0.4) + [IM.cluster_impurity(nc, M, [(0, 0), (0, 1)], 0.03, 0.5, 0.5)]
    Ub = np.block([[M, np.zeros((2, 2))], [np.zeros((2, 2)), M.T]])
    ch_bd = IM.site_impurities(bd, 0.03, 0.4, 0.4) + [IM.cluster_impurity(bd, Ub, [(0, 0), (0, 1), (0, 0), (0, 1)],
                                                                          0.03, 0.5, 0.5)]
    a = IM.ImpurityTransport(LT.grid_states(nc, N, (0.0, np.inf), sig), ch_nc).tensors(T, "heat")
    tr = IM.BogoliubovImpurityTransport(bd, N, ch_bd, (0.0, np.inf), sig)
    assert list(tr.sectors) == ["bdg"]
    b = tr.tensors(T, "heat")
    scale = abs(a["drude"][0, 0])
    for key in IM.PARTS:
        assert np.allclose(a[key], b[key], rtol=1e-7, atol=1e-10 * scale), (key, a[key], b[key])
    for key in ("side_jump", "adist", "skew3", "skew4"):
        assert abs(a["hall"][key]) > 1e-6 * scale, key
    a2 = IM.ImpurityTransport(LT.grid_states(nc, N, (0.0, np.inf), sig), ch_nc).second_order(T, "heat")
    b2 = tr.second_order(T, "heat")
    scale2 = np.max(np.abs(a2["drude"]))
    for key in IM.PARTS:
        assert np.allclose(a2[key], b2[key], rtol=1e-7, atol=1e-9 * scale2), key


def test_bogoliubov_sectors_amplitudes_and_spin():
    """Reduced basis: the alpha (particle columns of K(k)) and beta (Phi_p basis, profile U^T) sectors give the same
    Born rates as the mixed particle/hole amplitudes of lifetimes.grid_states (a complex cluster with offsets), spin
    q = +1 (alpha) and -1 (beta) in the responses convention, and para-unitary columns."""
    model = _afm()
    N, sig = 10, 0.3
    U = np.array([[1.0, 0.3 + 0.4j], [0.3 - 0.4j, 0.6]])
    ch = IM.cluster_impurity(model, U, [(0, 0), (1, 0)], 0.05, 0.5)
    mixed = LT.Lifetimes(LT.grid_states(model, N, (0.0, np.inf), sig), [ch]).total_rate()
    secs = IM.sector_states(model, N, (0.0, np.inf), sig)
    assert list(secs) == ["alpha", "beta"]
    ours = np.concatenate([LT.Lifetimes(st, [IM.sector_channel(ch, st)]).total_rate() for st in secs.values()])
    assert np.allclose(np.sort(ours), np.sort(mixed), rtol=1e-8)
    assert np.allclose(secs["alpha"].q, 1.0) and np.allclose(secs["beta"].q, -1.0)
    eta = np.array([1.0, -1.0])
    for name, st in secs.items():
        sgn = 1.0 if name == "alpha" else -1.0
        assert np.allclose(np.einsum("pi,i,pi->p", np.conj(st.u), sgn * eta, st.u).real, 1.0)
    with pytest.raises(NotImplementedError):
        IM.ImpurityTransport(LT.grid_states(model, N, (0.0, np.inf), sig), [ch])


def _afm_channels(model):
    return IM.site_impurities(model, 0.02, 0.4, 0.4) + [_afm_star(model, "A", 0.02, 0.4, 0.4),
                                                       _afm_star(model, "B", 0.02, 0.4, 0.4)]


def test_afm_extrinsic_hall_pt_symmetry():
    """PT-symmetric Neel antiferromagnet with a PT-symmetric disorder ensemble (impurities on both sublattices,
    stars centred on A and on B): every extrinsic part of the beta magnons is the transpose of the alpha one, so the
    heat Hall parts are opposite and cancel (no thermal Hall without a field), the spin Nernst parts add."""
    T, N, sig = 0.7, 12, 0.3
    model = _afm()
    tr = IM.BogoliubovImpurityTransport(model, N, _afm_channels(model), (0.0, np.inf), sig)
    heat, spin = tr.tensors(T, "heat"), tr.tensors(T, "spin")
    a, b = heat["sectors"]["alpha"], heat["sectors"]["beta"]
    scale = abs(a["drude"][0, 0])
    for key in IM.PARTS:
        assert np.allclose(a[key], b[key].T, rtol=1e-6, atol=1e-9 * scale), (key, a[key], b[key])
        assert abs(heat["hall"][key]) < 1e-9 * scale, key
    for key in ("side_jump", "adist", "skew3", "skew4"):
        assert abs(a["hall"][key]) > 1e-6 * scale, key
        assert np.isclose(spin["hall"][key], 2 * spin["sectors"]["alpha"]["hall"][key], rtol=1e-6)


def test_afm_extrinsic_hall_reduced_equals_bdg_basis():
    """The same antiferromagnet and disorder in the reduced basis (two sectors) and in the BdG basis (one sector with
    hole columns as virtual states): identical heat and spin Nernst tensors, all extrinsic parts.  Disorder: site
    impurities and an intracell A-B exchange defect with an extra kappa on A (rank 2); BdG profile of
    (1 + kappa) a^dag a + b^dag b + a b + a^dag b^dag: [[M, Delta], [Delta, M]], M = diag(1 + kappa, 1),
    Delta = sigma_x."""
    T, N, sig, kap = 0.7, 12, 0.3, 0.7
    out = {}
    for bdg in (False, True):
        model = _afm(bdg=bdg)
        if bdg:
            M, Dl = np.diag([1 + kap, 1.0]), np.array([[0.0, 1.0], [1.0, 0.0]])
            U = np.block([[M, Dl], [Dl, M]])
        else:
            U = np.array([[1 + kap, 1.0], [1.0, 1.0]])
        bond = IM.cluster_impurity(model, U, [(0, 0)] * U.shape[0], 0.03, 0.5, 0.5, "bond")
        tr = IM.BogoliubovImpurityTransport(model, N, IM.site_impurities(model, 0.02, 0.4, 0.4) + [bond],
                                            (0.0, np.inf), sig)
        out[bdg] = (tr.tensors(T, "heat"), tr.tensors(T, "spin"))
    for i in (0, 1):
        a, b = out[False][i], out[True][i]
        scale = abs(out[False][0]["drude"][0, 0])
        for key in IM.PARTS:
            assert np.allclose(a[key], b[key], rtol=1e-6, atol=1e-9 * scale), (i, key, a[key], b[key])
    assert abs(out[False][1]["hall"]["skew4"]) > 1e-6 * abs(out[False][1]["drude"][0, 0])


def test_afm_extrinsic_hall_concentration_scaling():
    """Star defects in the antiferromagnet: side jump, anomalous distribution and Gaussian skew independent of n_i,
    the non-Gaussian (V1^3) skew and kappa_xx proportional to 1/n_i (spin Nernst, alpha + beta)."""
    T, N, sig = 0.7, 12, 0.3
    model = _afm()
    res = [IM.bogoliubov_hall(model, N, [_afm_star(model, "A", n, 0.4, 0.4)], (0.0, np.inf), sig, T, "spin")
           for n in (0.02, 0.04)]
    a, b = res
    scale = abs(a["drude"][0, 0])
    for key in ("side_jump", "adist", "skew3", "skew4"):
        assert abs(a["hall"][key]) > 1e-6 * scale, key
    for key in ("side_jump", "adist", "skew4"):
        assert np.isclose(a["hall"][key], b["hall"][key], rtol=1e-6), key
    assert np.isclose(a["hall"]["skew3"], 2 * b["hall"]["skew3"], rtol=1e-6)
    assert np.isclose(a["drude"][0, 0], 2 * b["drude"][0, 0], rtol=1e-6)


# ---------------------------------------------------------------- second order in the temperature gradient
def test_second_order_drude_equals_engine_with_constant_rate():
    """Relaxation-time limit (ConstantRate): the Boltzmann tau^2 term of ImpurityTransport.second_order equals the
    kinetic engine's gradient Drude term, kappa^(2) per cell = -A_c L2 (heat and spin, both sectors of the AFM)."""
    T, N, gam = 0.8, 12, 0.4
    model = _afm()
    g = QKTGrid(model, N=N)
    tr = IM.BogoliubovImpurityTransport(model, N, [LT.ConstantRate(gam)], (0.0, np.inf), 0.3)
    scale = None
    for obs in ("heat", "spin"):                 # spin: zero (alpha and beta cancel in the PT-symmetric Drude term)
        ours = -model.lattice.cell_area * tr.second_order(T, obs)["drude"]
        ref = RS.second_order(g, T, obs, "gradient", tau=1 / gam)["tau"][2]
        scale = np.max(np.abs(ref)) if scale is None else scale / T
        assert scale > 0
        assert np.allclose(ours, ref, rtol=1e-7, atol=1e-9 * scale), obs


def test_second_order_extrinsic_pt_and_scaling():
    """PT-symmetric antiferromagnet and disorder: the terms linear in one extrinsic insertion cancel in the heat
    current and add in the spin current; star defects on A only: Drude and V1^3 skew ~ 1/n_i^2 (tau^2), side jump,
    anomalous distribution and Gaussian skew ~ 1/n_i (tau^1)."""
    T, N, sig = 0.7, 12, 0.3
    model = _afm()
    tr = IM.BogoliubovImpurityTransport(model, N, _afm_channels(model), (0.0, np.inf), sig)
    heat, spin = tr.second_order(T, "heat"), tr.second_order(T, "spin")
    scale = np.max(np.abs(heat["drude"]))
    assert scale > 0
    for key in ("side_jump", "adist", "skew3", "skew4"):
        a = np.max(np.abs(heat["sectors"]["alpha"][key]))
        assert a > 1e-8 * scale, key                    # the Gaussian skew is small here (4e-7 of the Drude term)
        assert np.max(np.abs(heat[key])) < 1e-6 * a, key
        assert np.allclose(spin[key], 2 * spin["sectors"]["alpha"][key], rtol=1e-6, atol=1e-10 * scale), key
    res = [IM.BogoliubovImpurityTransport(model, N, [_afm_star(model, "A", n, 0.4, 0.4)], (0.0, np.inf),
                                          sig).second_order(T, "spin") for n in (0.02, 0.04)]
    for key, ratio in (("drude", 4), ("skew3", 4), ("side_jump", 2), ("adist", 2), ("skew4", 2)):
        a, b = res[0][key], res[1][key]
        i = np.unravel_index(np.argmax(np.abs(a)), a.shape)
        assert np.isclose(a[i], ratio * b[i], rtol=1e-6), (key, a[i] / b[i])


# ---------------------------------------------------------------- conservation blocks (grid stability)
def _fm_aniso(K):
    cfg = _fm_cfg(False)
    cfg["anisotropy"] = {"K": K}
    return C.model_from_config(cfg)


def _fm_star(model):
    U = np.array([[4.0, -1, -1, -1], [-1, 1, 0, 0], [-1, 0, 1, 0], [-1, 0, 0, 1]])
    return [IM.cluster_impurity(model, U, [(0, 0), (0, 0), (1, 1), (0, 1)], 0.02, 0.5, 0.5, "star",
                                orbitals=[0, 1, 1, 1])]


def _inv3(k):
    """The two C3 invariants of a (c; a b) tensor and the size of its C3-forbidden (vector) part, relative."""
    a = (k[0, 0, 0] - k[0, 1, 1] - k[1, 0, 1] - k[1, 1, 0]) / 4
    b = (k[1, 1, 1] - k[1, 0, 0] - k[0, 0, 1] - k[0, 1, 0]) / 4
    vec = np.linalg.norm(np.einsum("caa->c", k)) + np.linalg.norm(np.einsum("aac->c", k))
    return a, b, vec / max(np.linalg.norm(k), 1e-300)


def test_two_magnon_bands_are_separate_conservation_blocks():
    """Ferromagnet with different anisotropies on A and B (K = [-0.1, -0.3]), Gaussian delta cut at 8 sigma: the two
    magnon bands are linked only through the Gaussian tail (~1e-14 of the largest rate), so each conserves its own
    number.  With exact connectivity (null_tol=0, the old behaviour) one constant is projected out and the second,
    numerically null mode amplifies the source by 1/eta: N = 9 gave a skew Hall part 20x off.  With the threshold
    blocks the linear tensors are grid stable (N = 9 vs 12)."""
    T, sig = 0.7, 0.3
    model = _fm_aniso([-0.1, -0.3])
    res = {}
    for N in (9, 12):
        tr = IM.ImpurityTransport(LT.grid_states(model, N, (0.0, np.inf), sig, shift=0.5, cutoff=8.0),
                                  _fm_star(model))
        res[N] = tr.tensors(T, "heat")
        assert len(tr.life._blocks) == 2
    old = IM.ImpurityTransport(LT.grid_states(model, 9, (0.0, np.inf), sig, shift=0.5, cutoff=8.0), _fm_star(model),
                               null_tol=0.0)
    old.tensors(T, "heat")
    assert len(old.life._blocks) == 1
    assert np.isclose(res[9]["drude"][0, 0], res[12]["drude"][0, 0], rtol=3e-3)
    for key in ("side_jump", "adist", "skew3", "skew4"):
        assert np.isclose(res[9]["hall"][key], res[12]["hall"][key], rtol=1e-2), key


def test_second_order_c3_symmetric_and_grid_converged():
    """Second order in grad T for the anisotropic ferromagnet (two conservation blocks): every part is C3 symmetric
    on a C3-symmetric grid, converged in N, and the C3-breaking grid (shift 0.5) converges to the same tensors.
    Before the conservation-block fix the skew parts were ~1e6, C3-breaking and changed sign between N = 12 and 15."""
    T, sig = 0.7, 0.3
    model = _fm_aniso([-0.1, -0.3])
    out = {}
    for N, shift in ((12, 0.0), (15, 0.0), (15, 0.5)):
        tr = IM.ImpurityTransport(LT.grid_states(model, N, (0.0, np.inf), sig, shift=shift, cutoff=8.0),
                                  _fm_star(model))
        out[(N, shift)] = tr.second_order(T, "heat")
    scale = np.max(np.abs(out[(15, 0.0)]["drude"]))
    for key in IM.PARTS:
        for N in (12, 15):
            a, b, vec = _inv3(out[(N, 0.0)][key])
            assert vec < 1e-9, (key, N, vec)
        b12, b15, b15s = (_inv3(out[x][key])[1] for x in ((12, 0.0), (15, 0.0), (15, 0.5)))
        assert abs(b12 - b15) < 2e-3 * max(abs(b15), 1e-6 * scale), (key, b12, b15)
        assert abs(b15s - b15) < 2e-3 * max(abs(b15), 1e-6 * scale), (key, b15s, b15)
    assert abs(_inv3(out[(15, 0.0)]["skew3"])[1]) > 1e-3 * scale              # a genuine skew part
