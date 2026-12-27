"""Fitting with published data (analysis.experimental_data, analysis.fitting): the digitized MnPS3 dispersion of
Wildes et al. (1998, via PRB 74, 094422 (2006), Fig. 13), the zone-boundary table of PRB 103, 024424 (2021), the
unresolved-doublet model and the splitting bound."""
import os

import numpy as np
import pytest

from qinetic.analysis import experimental_data as ED
from qinetic.analysis import fitting as FT
from qinetic.inputs import config as C

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = {"J1": "interaction.0.J", "J2": "interaction.1.J", "J3": "interaction.2.J", "K": "anisotropy.K"}


@pytest.fixture(scope="module")
def cfg():
    with open(os.path.join(ROOT, "tutorials", "44_parameter_fitting", "mnps3.toml"), "rb") as f:
        return tomllib.load(f)


def test_dataset_and_provenance():
    d = ED.mnps3_dispersion()
    assert d["k"].shape == (25, 2) and np.all(d["sigma"] > 0) and np.all(d["sigma"] >= d["measured_sigma"])
    assert "PRB 74, 094422" in d["provenance"].replace("Phys. Rev. B", "PRB") or "094422" in d["provenance"]
    assert np.isclose(np.linalg.norm(ED.rlu_to_cartesian("h", 2 / 3)), 4 * np.pi / (3 * np.sqrt(3)))   # K
    assert np.isclose(np.linalg.norm(ED.rlu_to_cartesian("k", 1.0)), 2 * np.pi / 3)                     # M
    zb = ED.mnps3_zone_boundary()
    assert len(zb["table"]) == 4 and zb["spin_echo_splitting"]["J"] == 0.064


def test_published_parameters_reproduce_gap_and_zone_corner(cfg):
    m = C.model_from_config(cfg)
    S, pub = 2.5, ED.MNPS3_PUBLISHED["package"]
    kap = -cfg["anisotropy"]["K"] * (2 * S - 1)
    J1, J2, J3 = pub["J1"][0], pub["J2"][0], pub["J3"][0]
    w0 = FT.magnon_frequencies(m, np.zeros((1, 2)))[0, 0]
    assert np.isclose(w0, np.sqrt(kap * (2 * S * (3 * J1 + 3 * J3) + kap)), rtol=1e-8)
    assert abs(w0 - 0.499) < 0.01
    wK = FT.magnon_frequencies(m, ED.rlu_to_cartesian("h", 2 / 3))[0]
    assert np.allclose(wK, S * (3 * J1 + 3 * J3 - 9 * J2) + kap, atol=1e-8)


def test_fit_recovers_published_constants(cfg):
    d = ED.mnps3_dispersion()
    fit = FT.fit_parameters(cfg, P, [FT.Dispersion(d["k"], d["omega"], d["sigma"])], x0=[1.3, 0.05, 0.5, -0.004])
    assert fit["success"] and fit["chi2_red"] < 3
    pub = ED.MNPS3_PUBLISHED["package"]
    for i, n in enumerate(("J1", "J2", "J3")):
        assert abs(fit["values"][i] - pub[n][0]) < 2 * np.hypot(fit["stderr"][i], pub[n][1])


def test_dmi_keeps_branches_degenerate_and_nonreciprocal(cfg):
    import copy
    c1 = copy.deepcopy(cfg)
    FT.set_path(c1, "interaction.3.D", 0.02)
    m = C.model_from_config(c1)
    K = ED.rlu_to_cartesian("h", 2 / 3)
    wK, wKp = FT.magnon_frequencies(m, K)[0], FT.magnon_frequencies(m, -K)[0]
    assert abs(wK[1] - wK[0]) < 1e-9
    assert np.isclose(abs(wK[0] - wKp[0]), 0.02 * 2 * 2.5 * 3 * np.sqrt(3), rtol=1e-6)      # 2 S D2 |nu(K)|
    M = ED.rlu_to_cartesian("k", 1.0)
    assert abs(FT.magnon_frequencies(m, M)[0, 0] - FT.magnon_frequencies(m, -M)[0, 0]) < 1e-9
    # the unresolved-doublet prediction is the mean of the lowest bands
    d = FT.Dispersion(np.r_[K, -K], np.zeros(2), unresolved=2)
    assert np.allclose(d.predict(m), np.mean(FT.magnon_frequencies(m, np.r_[K, -K])[:, :2], -1))


def test_unresolved_splitting_bound():
    # a doublet of two resolution-width Gaussians split by delta: the moment-matched width
    res, delta = 1.0, 0.4
    W = np.sqrt(res ** 2 + 2 * np.log(2) * delta ** 2)
    b = FT.unresolved_splitting_bound([W], [1e-9], res, 1e-9, z=0.0)
    assert np.isclose(b["delta_max"], delta, rtol=1e-6)
    # narrower than the resolution: bound from the errors only
    b = FT.unresolved_splitting_bound([0.99, 1.0], [0.02, 0.02], 1.0, 0.03)
    assert 0 < b["delta_max"] < 0.5 and b["excess"] < 0
    # the moment matching against a direct single-Gaussian fit of the sum of two Gaussians (delta < resolution)
    from scipy.optimize import curve_fit
    x = np.linspace(-4, 4, 2001); s = res / (2 * np.sqrt(2 * np.log(2)))
    y = np.exp(-0.5 * ((x - delta / 2) / s) ** 2) + np.exp(-0.5 * ((x + delta / 2) / s) ** 2)
    (A, s_fit), _ = curve_fit(lambda x, A, s: A * np.exp(-0.5 * (x / s) ** 2), x, y, p0=(2, s))
    assert np.isclose(2 * np.sqrt(2 * np.log(2)) * abs(s_fit), W, rtol=0.01)
