"""Parameter fitting (analysis.fitting): round trips on synthetic data of a known model.
  * INS dispersion of the Neel honeycomb antiferromagnet: J, D, K, B from both branches along Gamma-M-K-Gamma;
  * kappa_xy(T) of the honeycomb ferromagnet: D from the thermal Hall curve;
  * the uniform anisotropy and field of a ferromagnet cannot be separated (perfect correlation)."""
import copy
import os

import numpy as np

from qinetic.analysis import fitting as FT
from qinetic.cli.main import band_path
from qinetic.inputs import config as C

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(HERE, "..", "examples")
AFM = {"J": "interaction.0.J", "D": "interaction.1.D", "K": "anisotropy.K", "B": "field.Bz"}


def _afm():
    cfg = C.load(os.path.join(EX, "afm_honeycomb.toml"))
    cfg["field"]["Bz"] = 0.2
    return cfg


def _path(cfg, n=12):
    k, _, _, _ = band_path(C.model_from_config(cfg).lattice, n)
    return k


def test_magnon_frequencies_are_the_band_energies():
    cfg = _afm()
    m = C.model_from_config(cfg)
    k = _path(cfg)
    w = FT.magnon_frequencies(m, k)
    # field along z splits the two Neel branches by 2B at every k (exchange and anisotropy commute with S^z)
    assert w.shape == (len(k), 2) and np.allclose(w[:, 1] - w[:, 0], 2 * 0.2, atol=1e-9)


def test_ins_round_trip_noise_free_and_noisy():
    cfg = _afm()
    true = np.array([FT.get_path(cfg, p) for p in AFM.values()])
    k = _path(cfg)
    m = C.model_from_config(cfg)
    clean = FT.synthetic([FT.Dispersion(k, np.zeros((len(k), 2)))], m)
    x0 = true * np.array([1.3, 0.7, 1.4, 0.6])
    f = FT.fit_parameters(cfg, AFM, clean, x0=x0, absolute_sigma=True)
    assert f["success"] and np.allclose(f["values"], true, atol=1e-7)
    noisy = FT.synthetic([FT.Dispersion(k, np.zeros((len(k), 2)))], m, noise=0.01, seed=1)
    f = FT.fit_parameters(cfg, AFM, noisy, x0=x0, absolute_sigma=True)
    z = (f["values"] - true) / f["stderr"]
    assert np.all(np.abs(z) < 4) and 0.4 < f["chi2_red"] < 2.0


def test_hall_round_trip():
    cfg = C.load(os.path.join(EX, "fm_honeycomb.toml"))
    path = {"D": next(f"interaction.{i}.D" for i, it in enumerate(cfg["interaction"]) if it["type"] == "dmi")}
    true = FT.get_path(cfg, path["D"])
    m = C.model_from_config(cfg)
    T = np.array([0.3, 0.6, 1.0, 1.5])
    data = FT.synthetic([FT.HallCurve(T, np.zeros(4), N=24)], m)
    f = FT.fit_parameters(cfg, path, data, x0=[0.6 * true], absolute_sigma=True)
    assert abs(f["values"][0] - true) < 1e-6 * abs(true)


def test_ferromagnet_anisotropy_and_field_are_degenerate():
    cfg = C.load(os.path.join(EX, "fm_honeycomb.toml"))
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("anisotropy", {})["K"] = -0.05
    cfg.setdefault("field", {})["Bz"] = cfg.get("field", {}).get("Bz", 0.1) or 0.1
    m = C.model_from_config(cfg)
    k = _path(cfg)
    data = FT.synthetic([FT.Dispersion(k, np.zeros((len(k), 2)))], m, noise=0.005, seed=2)
    f = FT.fit_parameters(cfg, {"K": "anisotropy.K", "B": "field.Bz"}, data, absolute_sigma=True)
    assert np.all(f["unidentifiable"]) or abs(f["correlation"][0, 1]) > 0.999
