"""Keldysh as the reference of the kinetic routines: one test per row of docs/verification_keldysh.md (small, fast
grids).  Each test computes a response with the Green's functions of engines.keldysh / engines.keldysh_bosons and
with the kinetic routine it verifies, in the limit where the two must agree (Gamma -> 0, or the same Born order).
A new kinetic routine adds its row to the matrix and its test here."""
import os

import numpy as np
import pytest

from qinetic.inputs import config as C
from qinetic.engines import impurity as IM
from qinetic.engines import keldysh as KE
from qinetic.engines import keldysh_bosons as KB
from qinetic.engines import lifetimes as LT
from qinetic.engines import photogalvanic as PG
from qinetic.engines import responses as RS
from qinetic.engines.kinetic import QKTGrid, linear_MM

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
HALDANE = os.path.join(ROOT, "tutorials", "18_electrons_haldane", "input.toml")
RICE_MELE = os.path.join(ROOT, "tutorials", "43_photogalvanic_shift_injection", "input.toml")
KAGOME = os.path.join(ROOT, "tutorials", "04_lattices_and_orders", "input.toml")
AFM = os.path.join(ROOT, "examples", "afm_honeycomb.toml")


def _model(path, **field):
    cfg = C.load(path)
    if field:
        cfg.setdefault("field", {}).update(field)
    return C.model_from_config(cfg)


# ---------------------------------------------------------------- K1: fermions, linear Hall, intrinsic
def test_K1_bastin_gamma_to_zero_is_the_kinetic_intrinsic_hall():
    """Haldane model: Kubo-Bastin (Gamma -> 0) = Berry-curvature Kubo = responses.linear (electric drive)."""
    cfg = C.load(HALDANE)
    mu, T, N = -1.2, 0.05, 36
    ks = KE.KSpace.from_model(C.model_from_config(cfg), N=N, shift=0.37)
    r = KE.kubo_bastin(ks, mu, [1e-3])
    assert np.isclose(KE.hall(r)[0, 0], KE.hall(r, "intrinsic")[0], rtol=2e-2)
    g = QKTGrid(C.model_from_config({**cfg, "model": {**cfg["model"], "mu": mu}}), N=N, shift=0.37)
    ref = RS.linear(g, T, "charge", "electric")["hall"] / g.cell_area
    ours = float(KE.hall(KE.intrinsic(ks, mu, T=T), "intrinsic")[0])
    assert np.isclose(ours, ref, rtol=3e-3)


# ---------------------------------------------------------------- K2: fermions, linear Hall, Born + ladder
def test_K2_ladder_is_the_semiclassical_extrinsic_hall():
    """Massive Dirac fermions, white noise: Born self-energy + ladder = intrinsic + side jump + anomalous
    distribution + skew (4a), the semiclassical theory the kinetic equation implements (impurity.dirac_closed_forms)."""
    delta, mu, nV2 = 0.3, 0.7, 0.002
    H, dH = IM.dirac_hamiltonian(1.0, delta)
    kF = np.sqrt(mu ** 2 - delta ** 2)
    k, w = KE.lorentzian_polar_grid(kF, nV2 * mu / 4 * mu / kF, 120, 8, k_max=12.0)
    ks = KE.KSpace.continuum(H, dH, k, w)
    ch = IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(nV2))
    s = KE.streda_surface(ks, mu, KE.dirac_born_self_energy(mu, delta, 1.0, nV2), pairs=KE.PAIRS_2D,
                          disorder=KE.BornDisorder(ks, [ch]))
    cf = IM.dirac_closed_forms(mu, delta, 1.0, nV2)
    assert np.isclose(KE.hall_of(s, "surface"), float(cf["int"] + cf["sj"] + cf["adist"] + cf["sk4"]), rtol=5e-3)


# ---------------------------------------------------------------- K3: fermions, second order, shift current
def test_K3_photocurrent_gamma_to_zero_is_the_shift_current():
    rm = PG.BlochTable.from_model(C.model_from_config(C.load(RICE_MELE)))
    N, G = 4000, 0.03
    ks = KE.KSpace.from_table(rm, N=(N, 1), shift=0.5)
    w = np.array([2.2, 2.8])
    chi = KE.photocurrent(ks, w, 0.0, G, components=["xxx"])["chi"][0, 0, :, 0]
    sig = PG.shift_current(rm, w, mu=0.0, N=(N, 1), shift=0.5, broadening=2 * G, kind="lorentzian",
                           components=["xxx"])["sigma"]["xxx"]
    assert np.allclose(chi.real / 2, sig, rtol=0.1)


# ---------------------------------------------------------------- K4..K6: bosons (magnons, metric eta)
@pytest.mark.parametrize("path,field,T,obs", [(KAGOME, {}, 5.0, "heat"), (AFM, {"Bz": 0.2}, 0.5, "heat"),
                                              (AFM, {}, 0.5, "spin")])
def test_K4_magnon_hall_clean_limit_is_the_kinetic_transport(path, field, T, obs):
    """Smrcka-Streda moments with the Bose function (Gamma -> 0) = Matsumoto-Murakami = responses.linear transport
    (local current + magnetization), for a number-conserving and a Bogoliubov magnet."""
    g = QKTGrid(_model(path, **field), N=10)
    ref = linear_MM(g, T)[0 if obs == "heat" else 1]
    assert np.isclose(KB.clean_transport(g, T, obs), ref, rtol=1e-10)
    assert np.isclose(ref, RS.linear(g, T, obs, "gradient")["hall"] / g.cell_area, rtol=1e-8)


def test_K5_magnon_hall_wide_band_bath_tends_to_the_kinetic_result():
    g = QKTGrid(_model(AFM, Bz=0.2), N=10)
    r = KB.transport_hall(g, 0.5, [0.1, 0.05], "heat")
    dev = np.abs(r["value"] / r["clean"] - 1)
    assert dev[1] < dev[0] < 0.05


def test_K6_magnon_self_energy_onshell_is_the_lifetimes_rate():
    m = _model(AFM)
    g = QKTGrid(m, N=8)
    imps = IM.site_impurities(m, 0.02, 1.0)
    st = LT.grid_states(m, 8, (0.0, np.inf), 0.25)
    rt = LT.Lifetimes(st, {"A": imps[0], "B": imps[1], "g": LT.GilbertDamping(0.01)}).rates()
    life = LT.Lifetimes(st, {"A": imps[0]})
    on = KB.onshell_rates(g, KB.SumSelfEnergy(KB.BornSelfEnergy(g, imps, 0.25), KB.Gilbert(0.01, g.d)))
    assert np.allclose(on, life.on_grid(values=rt["A"] + rt["B"] + rt["g"]), rtol=1e-10)
