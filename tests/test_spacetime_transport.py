"""transport = "spacetime" in the nonlocal and spin Seebeck set-ups (nonlocal_pt.SpaceTimeTransport,
YIGMagnons.spacetime, nonlocal_pt.spacetime_from_grid): the coefficients of the space-time Boltzmann solver against
the drift-diffusion ones where the magnon mean free path is short, the exact plane-source Green's function against
lambda exp(-x / lambda) / 2 sigma, and the input-file runners."""
import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.constants import k as K_B, physical_constants

from qinetic.experiments import nonlocal_pt as NL, spin_seebeck as SS
from qinetic.experiments.yig_magnons import YIGMagnons

MEV = physical_constants["electron volt"][0] * 1e-3
PT = NL.PtContact(width=300e-9, thickness=10e-9, g_s=9.6e12)


@pytest.fixture(scope="module")
def yig():
    """YIG at 300 K with b and alpha_mr fitted to sigma_m = 5e5 S/m and lambda = 9.4 um (tutorial 64), small grid."""
    m = replace(YIGMagnons(L_b=200e-9, n_k=200, n_q=200).calibrate(5e5, 300.0, 9.4e-6), n_k=30)
    return m, m.spacetime(300.0, n_angles=6)


def test_yig_coefficients_equal_drift_diffusion(yig):
    """Short mean free path (nm) and slow number relaxation: sigma_m (relaxon D x chi), L (q = 0 solution) and the
    longest relaxation length equal the Boltzmann drift-diffusion values of YIGMagnons.coefficients (same grid)."""
    m, tr = yig
    c, dd = tr.coefficients(), m.coefficients(300.0)
    assert c.chi == pytest.approx(dd.chi, rel=1e-12)
    assert c.sigma_m == pytest.approx(dd.sigma_m, rel=1e-5)
    assert c.extra["sigma_N_current"] == pytest.approx(dd.sigma_N, rel=1e-8)
    assert c.L == pytest.approx(dd.L, rel=1e-8)
    assert c.kappa_m == pytest.approx(dd.kappa_m, rel=1e-8)
    assert c.tau == pytest.approx(dd.tau, rel=1e-8)
    assert c.lambda_m == pytest.approx(dd.lambda_m, rel=1e-4)
    assert c.extra["lambda_diffusive"] == pytest.approx(c.lambda_m, rel=1e-4)


def test_green_function_is_diffusive_far_from_the_source(yig):
    _, tr = yig
    d = np.array([0.5, 2.0, 10.0, 30.0]) * 1e-6
    assert np.max(np.abs(tr.green(d) / tr.green_diffusion(d) - 1)) < 1e-5
    a = NL.nonlocal_noninvasive(PT, PT, tr, d, 200e-9)
    b = NL.nonlocal_noninvasive(PT, PT, tr, d, 200e-9, model="diffusion")
    assert np.max(np.abs(a["R"] / b["R"] - 1)) < 2e-3
    assert np.all(np.diff(a["R"]) < 0)


def test_noninvasive_diffusion_closed_form():
    """model 'diffusion' with a MagnonChannel: mu(d) = J w/t lambda e^{-d/lambda} / 2 sigma, J loaded by the medium."""
    ch = NL.MagnonChannel(sigma_m=5e5, lambda_m=9.4e-6)
    d, film, I = 5e-6, 200e-9, 1e-4
    r = NL.nonlocal_noninvasive(PT, PT, ch, d, film, current=I, model="diffusion")
    geo = PT.width / film
    Gi, G0 = PT.contact_conductance(), ch.lambda_m / (2 * ch.sigma_m)
    J = Gi * PT.accumulation(PT.current_density(I)) / (1 + Gi * G0 * geo)
    mu = J * geo * G0 * math.exp(-d / ch.lambda_m)
    assert r["mu_d"][0] == pytest.approx(mu, rel=1e-12)
    assert r["V"][0] == pytest.approx(PT.detection_field(PT.contact_conductance() * mu) * PT.length, rel=1e-12)


def test_lsse_accepts_spacetime_transport(yig):
    _, tr = yig
    a = SS.lsse_1d(2e-6, tr, PT)
    b = SS.lsse_1d(2e-6, tr.channel(), PT)
    assert a["sigma_sse"] == pytest.approx(b["sigma_sse"], rel=1e-14) and a["sigma_sse"] != 0


def test_short_relaxation_length_departs_from_diffusion(yig):
    """FMR damping alpha = 1e-4 (no fit): lambda is comparable to the mean free path (200 nm boundaries), the exact
    decay length differs from the diffusive sqrt(sigma_N / R)."""
    m, _ = yig
    mf = replace(m, alpha_mr=1e-4)
    c = mf.spacetime(300.0, n_angles=6).coefficients()
    assert c.lambda_m > 1.5 * mf.coefficients(300.0).lambda_m


def _sq_fm():
    return {"model": {"name": "square FM", "S": 1.0},
            "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0], "sites": [[0.0, 0.0]], "spins": [1]},
            "interaction": [{"type": "heisenberg", "J": -1.0, "shell": 1}], "field": {"Bz": 0.05}}


def test_grid_bridge_matches_bulk_from_engine():
    """spacetime_from_grid (number-conserving relaxation time + Gilbert) against bulk_from_engine on the same
    grid: chi exactly, L and kappa (Kubo-like q = 0 solutions) and sigma_m, lambda_m."""
    g = SS.build_grid(_sq_fm(), N=16)
    kw = dict(energy_unit=MEV, length_unit=5e-10, layer_spacing=5e-10, alpha_G=1e-3)
    T = 0.3 * MEV / K_B
    b = NL.bulk_from_engine(g, T, 1e-13, **kw)
    c = NL.spacetime_from_grid(g, T, 1e-13, **kw).coefficients()
    assert c.chi == pytest.approx(b.chi, rel=1e-12)
    assert c.L == pytest.approx(b.L, rel=1e-3)
    assert c.kappa_m == pytest.approx(b.kappa_m, rel=1e-3)
    # sigma: against the band sum of band_boltzmann (on this coarse grid the Drude sum of responses.linear, used by
    # bulk_from_engine, differs by ~10 % near the gap; both agree on fine grids, test_experiments_nonlocal_lsse)
    from scipy.constants import hbar
    sig = NL.band_boltzmann(g, 0.3)["sigma"] / g.cell_area * (1e-13 * MEV / hbar) / (hbar * 5e-10)
    assert c.extra["sigma_N_current"] == pytest.approx(sig, rel=1e-3)
    assert c.sigma_N == pytest.approx(sig, rel=1e-3)
    assert c.lambda_m == pytest.approx(math.sqrt(sig / b.relaxation), rel=1e-3)
    with pytest.raises(ValueError):
        NL.spacetime_from_grid(g, T, 1e-13, energy_unit=MEV, length_unit=5e-10, layer_spacing=5e-10)


def test_runners_with_spacetime_transport():
    from qinetic import config as C
    from qinetic.experiments.runners import RUNNERS
    cfg = _sq_fm()
    cfg["units"] = {"energy_meV": 1.0, "length_A": 5.0, "layer_spacing_A": 5.0}
    model = C.model_from_config(cfg)
    ex = {"type": "nonlocal", "N": 16, "N_spacetime": 12, "T": 3.5, "transport": "spacetime",
          "distances_um": [0.5, 1.0]}
    data, _ = RUNNERS["nonlocal"](model, cfg, ex)
    assert np.isfinite(data["lambda_m"]) and len(data["R_1w_noninvasive"]) == 2
    ex = {"type": "spin_seebeck", "N": 16, "N_spacetime": 12, "T": [3.5], "transport": "spacetime"}
    data, _ = RUNNERS["spin_seebeck"](model, cfg, ex)
    assert np.isfinite(data["sigma_sse"][0])
    with pytest.raises(C.ConfigError):
        RUNNERS["nonlocal"](model, cfg, {"type": "nonlocal", "N": 16, "transport": "ballistic"})
