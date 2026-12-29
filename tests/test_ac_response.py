"""Finite-frequency responses (engines.ac_response): Drude form and weight, omega -> 0 against the DC engines (TKNN of
the Haldane model, magnon spin and heat), the tight-binding f-sum rule, Kramers-Kronig, the two-magnon (pair)
continuum against its closed form, antiferromagnetic resonance (Kittel, Phys. Rev. 82, 565 (1951); Keffer and
Kittel, Phys. Rev. 85, 329 (1952)) with its selection rules, and the second-order response at 2 omega and 0
(Sodemann and Fu, PRL 115, 216806 (2015))."""
import copy
import os

import numpy as np
import pytest

from qinetic.engines import ac_response as AC
from qinetic.engines import responses as R
from qinetic.engines.kinetic import QKTGrid
from qinetic.engines.lifetimes import drude_tensor
from qinetic.inputs import config as C

TUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tutorials")


def honeycomb_fermions(M=0.0, t2=0.0, mu=0.0, t=(1.0, 1.0, 1.0)):
    """Spinless electrons on the honeycomb lattice: graphene (t2 = 0), Haldane model (phi = pi/2), strained bonds t."""
    cfg = {"model": {"name": "honeycomb electrons", "hamiltonian": "quadratic", "statistics": "fermi", "mu": mu},
           "lattice": {"type": "honeycomb"},
           "onsite": [{"site": 0, "eps": M}, {"site": 1, "eps": -M}],
           "hopping": [{"bonds": [[0, 1, 0, 0, -t[0]], [0, 1, -1, 1, -t[1]], [0, 1, 0, 1, -t[2]]]}],
           "charges": {"charge": [1, 1]}}
    if t2:
        cfg["hopping"].append({"bonds": [[0, 0, 1, 0, 0.0, t2], [0, 0, -1, 1, 0.0, t2], [0, 0, 0, -1, 0.0, t2],
                                         [1, 1, 1, 0, 0.0, -t2], [1, 1, -1, 1, 0.0, -t2], [1, 1, 0, -1, 0.0, -t2]]})
    return C.model_from_config(cfg)


def square_afm(B=0.0, kappa=0.05, S=1.0, bdg=True, vertex=False):
    """Square-lattice Neel AFM, J = 1, easy axis kappa (classical gap), field B along z.  vertex=True: the B1g
    Fleury-Loudon operator sum_<ij> (+1 x bonds, -1 y bonds) S_i.S_j on the same order."""
    ints = ([{"type": "heisenberg", "J": 1.0, "shell": 1, "direction": [1.0, 0.0]},
             {"type": "heisenberg", "J": -1.0, "shell": 1, "direction": [0.0, 1.0]}] if vertex else
            [{"type": "heisenberg", "J": 1.0, "shell": 1}])
    cfg = {"model": {"name": "square AFM", "S": S, "bdg": bdg, "quantum_anisotropy": False},
           "lattice": {"type": "square_neel", "spins": [1, -1]}, "interaction": ints}
    if not vertex:
        cfg["anisotropy"] = {"K": -kappa}
        if B:
            cfg["field"] = {"Bz": B}
    return C.model_from_config(cfg)


# ------------------------------------------------------------------ helpers
def test_kramers_kronig_of_a_drude_and_lorentz_response():
    w = np.linspace(0.0, 400.0, 400001)
    D, tau, w0, g0, f0 = 0.7, 2.0, 3.0, 0.4, 1.3
    sig = D / (1 / tau - 1j * w) + 1j * f0 * w / (w0 ** 2 - w ** 2 - 1j * g0 * w)
    ev = np.array([0.5, 2.0, 3.0, 5.0])
    im = AC.kramers_kronig(w, np.real(sig), ev)
    ref = np.imag(D / (1 / tau - 1j * ev) + 1j * f0 * ev / (w0 ** 2 - ev ** 2 - 1j * g0 * ev))
    assert np.max(np.abs(im - ref)) < 2e-3 * np.max(np.abs(ref))


# ------------------------------------------------------------------ linear, fermions
def test_drude_form_and_weight_of_a_metal():
    g = QKTGrid(honeycomb_fermions(mu=0.5), N=61)         # N not a multiple of 3: no Dirac point on the grid
    T, tau = 0.1, 7.0
    w = np.array([0.0, 0.05, 0.3, 1.0])
    out = AC.linear_ac(g, w, T, tau)
    D = out["drude_weight"]
    for i, om in enumerate(w):
        assert np.allclose(out["drude"][i] * (1 / tau - 1j * om), D, rtol=1e-12, atol=1e-14)
    ref = drude_tensor(g, T, 1.0, "charge") * g.cell_area
    assert np.allclose(D, ref, rtol=1e-8, atol=1e-12)
    assert abs(D[0, 0] - D[1, 1]) < 1e-8 * D[0, 0] and abs(D[0, 1]) < 1e-10      # C3: isotropic
    assert np.allclose(out["sigma"], out["drude"] + out["interband"], atol=1e-14)


def test_omega_to_zero_is_tknn_and_the_dc_hall_coefficient():
    g = QKTGrid(honeycomb_fermions(M=0.2, t2=0.1), N=90)
    T = 0.01
    out = AC.linear_ac(g, [0.0], T, tau=1e3, gamma=1e-4)
    sxy = np.real(out["hall"][0])
    assert abs(abs(sxy) * 2 * np.pi / g.cell_area - 1.0) < 2e-3                  # |C| e^2/h, C = +-1 (tutorial 18)
    dc = R.linear(g, T, "charge", "electric")["hall"]
    assert abs(sxy - dc) < 1e-3 * abs(dc)
    assert np.max(np.abs(out["drude_weight"])) < 1e-12                         # insulator: no Drude weight


def test_fsum_rule_insulator_exact():
    g = QKTGrid(honeycomb_fermions(M=0.2, t2=0.1), N=48)        # gap 0.64: smooth bands, exact on the grid
    T = 0.01
    w = AC.optical_weights(g, T)
    for a in (0, 1):
        assert abs(w["total"][a, a] - AC.fsum_rule(g, T, a)) < 1e-8 * abs(AC.fsum_rule(g, T, a))


def test_kramers_kronig_consistency_of_qinetic_sigma():
    g = QKTGrid(honeycomb_fermions(M=0.2, mu=0.4), N=48)
    w = np.linspace(0.0, 40.0, 8001)
    out = AC.linear_ac(g, w, T=0.1, tau=5.0, gamma=0.1)
    s = out["sigma"][:, 0, 0]
    ev = np.array([0.3, 1.0, 2.5, 5.0])
    im = AC.kramers_kronig(w, np.real(s), ev)
    assert np.max(np.abs(im - np.interp(ev, w, np.imag(s)))) < 5e-3 * np.max(np.abs(s))


# ------------------------------------------------------------------ linear, magnons
@pytest.fixture(scope="module")
def zk_grid():
    cfg = C.load(os.path.join(TUT, "03_spin_nernst", "input.toml"))
    cfg = copy.deepcopy(cfg)
    cfg["anisotropy"] = {"K": -0.02}                    # gap: no Goldstone mode on the grid
    return QKTGrid(C.model_from_config(cfg), N=60, shift=0.5)


@pytest.mark.parametrize("drive,observable", [("force", "spin"), ("zeeman", "spin"), ("force", "heat")])
def test_magnon_omega_to_zero_matches_dc(zk_grid, drive, observable):
    """force/spin: the spin Nernst coefficient of Zyuzin and Kovalev (local part; its Drude part vanishes, the two
    magnon branches carry opposite spin); zeeman/spin and force/heat: Drude parts, no Hall part in this model."""
    g, T, tau = zk_grid, 0.5, 40.0
    out = AC.linear_ac(g, [0.0], T, tau, observable=observable, drive=drive, gamma=1e-5, vacuum=False)
    dc = R.linear(g, T, observable, drive, tau=tau)
    pairs = ((np.real(out["hall"][0]), dc["hall_local"]), (np.real(out["drude"][0, 0, 0]), dc["drude_xx_tau"]))
    for ours, ref in pairs:
        scale = max(abs(dc["hall_local"]), abs(dc["drude_xx_tau"]))       # force/spin: the Drude part is zero
        assert abs(ours - ref) < 2e-3 * max(abs(ref), 1e-6 * scale)


def test_square_afm_dispersion_and_two_magnon_continuum():
    """B1g Fleury-Loudon operator O = sum_<ij> w_ij S_i.S_j: pairs alpha_k beta_-k with amplitude 4 S g~_k A/Omega_k,
    A = 4JS + 2 kappa S, g~ = (cos kx - cos ky)/2, Omega = sqrt(A^2 - (4JS g_k)^2) (derivation in tutorial 50)."""
    S, kappa = 1.0, 0.05
    g = QKTGrid(square_afm(kappa=kappa, S=S), N=40)
    kx, ky = g.k[..., 0], g.k[..., 1]
    gam, gt = 0.5 * (np.cos(kx) + np.cos(ky)), 0.5 * (np.cos(kx) - np.cos(ky))
    A = 4 * S + 2 * kappa * S
    Om = np.sqrt(A ** 2 - (4 * S * gam) ** 2)
    Lp = np.sort(g.L, axis=-1)[..., -2:]
    assert np.max(np.abs(Lp - Om[..., None])) < 1e-9
    w = np.linspace(0.0, 10.0, 501)
    res = AC.susceptibility(g, w, 0.02, square_afm(S=S, vertex=True), gamma=0.05)
    ref = float(np.mean((4 * S * gt * A / Om) ** 2))
    assert abs(res["weight"]["pair"] - ref) < 1e-9 * ref
    assert abs(res["weight"]["thermal"]) < 1e-6 * ref
    assert np.min(np.imag(res["chi"][1:])) > -1e-10 * np.max(np.imag(res["chi"]))
    sz = AC.susceptibility(g, w, 0.02, np.broadcast_to(np.asarray(g.model.spin, complex), g.K.shape), gamma=0.05)
    assert abs(sz["weight"]["total"]) < 1e-10 and np.max(np.abs(sz["chi"])) < 1e-10      # S^z conserved


def test_afmr_kittel_keffer_and_selection_rules():
    S, kappa, B = 1.0, 0.05, 0.2
    HE, HA = 4 * S, 2 * kappa * S
    w0 = np.sqrt(HA * (2 * HE + HA))
    L, _ = AC.resonance_weights(square_afm(B=B, kappa=kappa, S=S))
    assert np.allclose(np.sort(L), [w0 - B, w0 + B], atol=1e-10)
    m = square_afm(B=B, kappa=kappa, S=S)
    for h in ((1, 1j, 0), (1, -1j, 0)):
        L, wt = AC.resonance_weights(m, h=np.array(h) / np.sqrt(2))
        assert np.sum(wt > 1e-8 * np.max(wt)) == 1                            # one branch per helicity
    L, wz = AC.resonance_weights(m, h=(0, 0, 1))
    assert np.max(np.abs(wz)) < 1e-12                                          # h along the easy axis: no absorption
    chi, _ = AC.magnetic_susceptibility(square_afm(kappa=kappa, S=S), [0.0], gamma=1e-9)
    assert abs(np.real(chi[0, 0, 0]) - 1.0 / (2 * 4 + 2 * kappa)) < 1e-8      # chi_perp = 1/(2 z J + 2 kappa)


# ------------------------------------------------------------------ second order
@pytest.fixture(scope="module")
def nlh_grid():
    cfg = C.load(os.path.join(TUT, "19_nonlinear_hall", "input.toml"))
    return QKTGrid(C.model_from_config(cfg), N=90)


def test_second_order_static_limit_is_the_exact_dc_solution(nlh_grid):
    g, T, tau = nlh_grid, 0.05, 30.0
    for a in (0, 1):
        e = np.eye(2)[a]
        J = AC.second_order_ac(g, 0.0, T, tau, e)
        for c in (0, 1):
            ref = g.cell_area * g.nonlinear_exact(T, c, a, tau, kind="charge", form="electric")
            assert abs(J["J2w"][c] - ref) < 1e-10 * max(abs(ref), 1e-8)
            assert abs(J["J0"][c] - 2 * ref) < 1e-10 * max(abs(ref), 1e-8)


def test_second_order_sodemann_fu_frequency_structure(nlh_grid):
    """Below the interband gap the exact result follows tau chi^(1) / (1 - i w tau) at 2w (Berry curvature dipole)."""
    g, T, tau = nlh_grid, 0.05, 30.0
    chi1 = R.second_order(g, T, "charge", "electric")[1]
    for om in (0.01, 0.03):
        ex = AC.second_order_ac(g, om, T, tau, (1.0, 0.0))
        se = AC.second_order_ac(g, om, T, tau, (1.0, 0.0), method="series")
        F2, F1, _, R1 = AC.sodemann_fu_factors(om, tau)
        sf = tau * F1 * chi1[:, 0, 0]
        assert abs(ex["J2w"][1] - se["J2w"][1]) < 2e-2 * abs(se["J2w"][1])
        assert abs(se["J2w"][1] - sf[1]) < 2e-2 * abs(sf[1])
        assert abs(se["J0"][1] - 2 * tau * R1 * chi1[1, 0, 0]) < 2e-2 * abs(2 * tau * R1 * chi1[1, 0, 0])


# ------------------------------------------------------------------ final-state interactions (two-magnon ladder)
def test_b1g_ladder_with_final_state_interactions_matches_canali_girvin_chubukov_frenkel():
    """B1g Raman line of the S = 1/2 square AFM with the ladder of Canali and Girvin, PRB 45, 7127 (1992) and
    Chubukov and Frenkel, PRB 52, 9760 (1995): the grid susceptibility (ac_response, Fleury-Loudon operator, ladder
    in the pair channel) against the independent 2D-mesh ladder of bethe_salpeter.SquareAFMRaman ('lswt' vertex,
    the full LSWT B1g vertex) and the bare van Hove edge 2 x 4JS."""
    from qinetic.engines import bethe_salpeter as BS
    S, kappa = 0.5, 1e-3
    g = QKTGrid(square_afm(kappa=kappa, S=S), N=160, shift=0.5)
    fl = square_afm(S=S, vertex=True)
    w = np.linspace(1.5, 4.5, 601)
    res = AC.susceptibility(g, w, 0.0, fl, gamma=0.03, interaction=AC.square_afm_b1g_ladder(fl, S, 1.0, kappa))
    # Tamm-Dancoff bubble = the pair channel up to the anti-resonant tail
    assert np.max(np.abs(np.imag(res["chi_bare"]) - np.imag(res["pair"]))) < 1e-2 * np.max(np.imag(res["pair"]))
    wb = w[np.argmax(np.imag(res["chi_bare"]))]
    assert abs(wb - 8 * S) < 0.05                                              # bare: divergence at 2 x 4JS
    wi = BS.peak(w, np.imag(res["chi_interacting"]))[0]
    ref = BS.SquareAFMRaman(S, 1.0, "lswt")
    ref.ladder(n=200, n_nu=801)
    wr = ref.peak()
    assert abs(wr - 2.814) < 0.01                                              # tutorial 49 (mesh n = 600: 2.814 J)
    assert abs(wi - wr) < 0.03
    assert np.min(np.imag(res["chi_interacting"])) > -1e-8 * np.max(np.imag(res["chi_interacting"]))


def test_ladder_kernel_zero_is_the_bare_bubble():
    S = 0.5
    g = QKTGrid(square_afm(kappa=0.01, S=S), N=40, shift=0.5)
    fl = square_afm(S=S, vertex=True)
    w = np.linspace(0.5, 4.5, 41)
    inter = AC.square_afm_b1g_ladder(fl, S, 1.0, 0.01)
    inter["kernel"] = np.zeros((1, 1))
    res = AC.susceptibility(g, w, 0.0, fl, gamma=0.05, interaction=inter)
    assert np.allclose(res["chi_interacting"], res["chi_bare"], rtol=1e-12, atol=1e-14)


# ------------------------------------------------------------------ magnetization currents of the thermal drive
def test_ac_thermal_hall_transport_at_zero_frequency_is_matsumoto_murakami():
    """Owerre honeycomb ferromagnet (tutorial 02): the force-driven AC heat Hall coefficient plus the static
    magnetization correction equals at omega -> 0 the transport kappa_xy of the gradient drive and the
    Matsumoto-Murakami closed form (kinetic.linear_MM; PRL 106, 197202 (2011))."""
    from qinetic.engines.kinetic import linear_MM
    g = QKTGrid(C.model_from_config(C.load(os.path.join(TUT, "02_thermal_hall", "input.toml"))), N=48, shift=0.5)
    T = 0.5
    out = AC.linear_ac(g, [0.0, 0.1], T, tau=1e4, observable="heat", drive="force", gamma=1e-6, vacuum=False,
                       magnetization=True)
    mm = linear_MM(g, T)[0] * g.cell_area
    grad = R.linear(g, T, "heat", "gradient")["hall"]
    assert abs(np.real(out["hall_transport"][0]) - mm) < 1e-4 * abs(mm)
    assert abs(grad - mm) < 1e-6 * abs(mm)
    assert abs(out["magnetization_correction"]) > 0.1 * abs(mm)                 # the correction matters
    corr = out["hall_transport"] - out["hall"]
    assert np.allclose(corr, out["magnetization_correction"])                   # frequency independent


# ------------------------------------------------------------------ second order: thermal drive, tau_n(k)
@pytest.fixture(scope="module")
def afm_grid():
    """Neel honeycomb AFM with Kane-Mele DMI (examples/afm_honeycomb.toml): zero-field nonlinear heat response."""
    cfg = C.load(os.path.join(TUT, "..", "examples", "afm_honeycomb.toml"))
    return QKTGrid(C.model_from_config(cfg), N=36, shift=0.5)


def test_second_order_force_static_limit_is_the_dc_thermal_solution(afm_grid):
    """Thermal (Luttinger) drive, gradient dT along x: J(2w -> 0) = J(0)/2 = the exact DC heat current of
    QKTGrid.nonlinear_exact (form 'luttinger') with the engine field -grad T/T (heat current)."""
    g, T, tau = afm_grid, 1.0, 20.0
    from qinetic.engines.responses import _sign
    ours, refs = [], []
    for a in (0, 1):
        J = AC.second_order_ac(g, 0.0, T, tau, np.eye(2)[a], "heat", drive="force")
        for c in (0, 1):
            refs.append(g.cell_area * _sign("heat") * g.nonlinear_exact(T, c, a, tau, kind="heat", form="luttinger")
                        / T ** 2)
            ours.append((J["J2w"][c], J["J0"][c]))
    scale = max(abs(x) for x in refs)                       # some components vanish by symmetry
    assert scale > 0
    for (j2, j0), ref in zip(ours, refs):
        assert abs(j2 - ref) < 1e-10 * scale and abs(j0 - 2 * ref) < 1e-10 * scale


def _tau_k(g, tau0):
    kx, ky = g.k[..., 0], g.k[..., 1]
    return tau0 * (1.0 + 0.3 * np.cos(kx + 0.4 * ky)[..., None] + 0.1 * np.arange(g.d)[None, None, :])


@pytest.mark.parametrize("drive,observable,fixture", [("force", "heat", "afm_grid"), ("electric", "charge", "nlh_grid")])
def test_second_order_tau_k_static_limit_is_the_dc_series(request, drive, observable, fixture):
    """Mode-resolved tau_n(k): omega -> 0 approaches responses.second_order(..., tau=tau_n(k))['tau']['total']
    (force: transport=False, the state's current) as tau grows, the difference being the next order in 1/tau."""
    g = request.getfixturevalue(fixture)
    T = 1.0 if drive == "force" else 0.05
    tconst = AC.second_order_ac_tensor(g, 0.0, T, np.full(g.L.shape, 30.0), observable, drive=drive)["2w"]
    tscal = AC.second_order_ac_tensor(g, 0.0, T, 30.0, observable, drive=drive)["2w"]
    assert np.max(np.abs(tconst - tscal)) < 1e-12 * np.max(np.abs(tscal))
    errs = []
    for t0 in (20.0, 80.0):
        tk = _tau_k(g, t0)
        ac = np.real(AC.second_order_ac_tensor(g, 0.0, T, tk, observable, drive=drive)["2w"])
        kw = dict(transport=False) if drive == "force" else {}
        dc = R.second_order(g, T, observable, drive, tau=tk, **kw)["tau"]["total"]
        errs.append(np.max(np.abs(ac - dc)) / np.max(np.abs(dc)))
    assert errs[1] < 2e-2 and errs[1] < 0.5 * errs[0]


def test_second_order_force_finite_frequency_series_vs_exact(afm_grid):
    """Below the magnon gap the exact thermal second-order response at 2w follows the frequency factors of the
    DC pieces (method 'series'), as for the electric drive (Sodemann-Fu structure)."""
    g, T, tau = afm_grid, 1.0, 40.0
    for om in (0.01, 0.025):
        ex = AC.second_order_ac(g, om, T, tau, (1.0, 0.0), "heat", drive="force")
        se = AC.second_order_ac(g, om, T, tau, (1.0, 0.0), "heat", drive="force", method="series")
        for key in ("J2w", "J0"):
            sc = np.max(np.abs(se[key]))
            assert np.max(np.abs(ex[key] - se[key])) < 3e-2 * sc


# ------------------------------------------------------------------ [ac] table of the input file
def test_ac_table_runs_with_qkt_run(tmp_path, capsys):
    """Tutorial 50's input.toml with a small grid: `qkt check` and `qkt run` accept the [ac] table (no unknown keys)
    and ac.json holds linear_ac of the same grid; order 2 (graphene is centrosymmetric) vanishes."""
    import json
    from qinetic.cli.main import main
    from qinetic.inputs.validate import unknown_keys
    src = os.path.join(TUT, "50_finite_frequency", "input.toml")
    assert unknown_keys(C.load(src)) == []
    text = open(src).read().replace("N = 301", "N = 31").replace("num = 151", "num = 4").replace("orders = [1]",
                                                                                                "orders = [1, 2]")
    p = tmp_path / "ac.toml"
    p.write_text(text)
    assert main(["check", str(p)]) == 0
    assert main(["run", str(p), "-o", str(tmp_path / "out")]) == 0
    assert "unknown" not in capsys.readouterr().err
    res = json.load(open(tmp_path / "out" / "ac.json"))
    cfg = C.load(str(p))
    g = QKTGrid(C.model_from_config(cfg), N=31)
    w = np.linspace(0.0, 1.5, 4)
    ref = AC.linear_ac(g, w, 0.025, 1 / 0.02, gamma=0.02)["sigma"]
    sig = np.array(res["linear"][0]["sigma"])
    sig = sig[..., 0] + 1j * sig[..., 1] if sig.ndim == 4 else sig
    assert np.allclose(sig, ref, rtol=1e-10, atol=1e-14)
    assert os.path.exists(tmp_path / "out" / "ac.csv")
    ch = np.array(res["second"][0]["chi_0"])
    assert np.max(np.abs(ch)) < 1e-10
